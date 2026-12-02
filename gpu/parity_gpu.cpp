#define INITGUID
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <stdlib.h>
#include <vector>
#include <string>

static void sk_printf(const char* fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    fprintf(stdout, "\n");
    fflush(stdout);
    va_end(ap);
}

static void sk_fail(const char* what, HRESULT hr)
{
    sk_printf("pgpu: FAIL %s hr=0x%08lX", what, static_cast<unsigned long>(hr));
}

static bool sk_read_file(const char* path, std::vector<uint8_t>& out)
{
    out.clear();
    FILE* f = fopen(path, "rb");
    if (!f)
        return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long n = ftell(f);
    if (n < 0) { fclose(f); return false; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    out.resize(static_cast<size_t>(n));
    bool ok = (n == 0) || fread(out.data(), 1, static_cast<size_t>(n), f) == static_cast<size_t>(n);
    fclose(f);
    if (!ok)
        out.clear();
    return ok && n > 0;
}

static D3D12_RESOURCE_BARRIER sk_transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER b;
    memset(&b, 0, sizeof(b));
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    return b;
}

static D3D12_RESOURCE_DESC sk_buffer_desc(UINT64 bytes)
{
    D3D12_RESOURCE_DESC d;
    memset(&d, 0, sizeof(d));
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = bytes;
    d.Height = 1;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

struct sk_job
{
    std::string name;
    std::string vs_path;
    std::string gs_path;
    UINT stride_words;
    bool pixel;
};

static bool sk_load_jobs(const char* manifest, std::vector<sk_job>& jobs)
{
    FILE* f = fopen(manifest, "r");
    if (!f)
        return false;
    char line[4096];
    while (fgets(line, sizeof(line), f))
    {
        char name[512] = "";
        char vs_path[2048] = "";
        char gs_path[2048] = "";
        char kind[16] = "";
        unsigned stride = 0;
        int n = sscanf(line, "%511s %2047s %2047s %u %15s", name, vs_path, gs_path, &stride, kind);
        if (n < 4)
            continue;
        if (name[0] == '#' || stride == 0)
            continue;
        sk_job job;
        job.name = name;
        job.vs_path = vs_path;
        job.gs_path = gs_path;
        job.stride_words = stride;
        job.pixel = (n >= 5 && !strcmp(kind, "ps"));
        jobs.push_back(job);
    }
    fclose(f);
    return !jobs.empty();
}

struct sk_typed_job
{
    std::string name;
    std::string dxil_path;
    std::string in_path;
    UINT format;
    UINT element_bytes;
    UINT count;
    bool lift;
};

static bool sk_load_typed_jobs(const char* manifest, std::vector<sk_typed_job>& jobs)
{
    FILE* f = fopen(manifest, "r");
    if (!f)
        return false;
    char line[8192];
    while (fgets(line, sizeof(line), f))
    {
        char kind[16] = "";
        char name[512] = "";
        char dxil[4096] = "";
        char in_path[4096] = "";
        unsigned format = 0, element_bytes = 0, count = 0;
        int n = sscanf(line, "%511s %511s %4095s %u %u %u %4095s", kind, name, dxil, &format, &element_bytes, &count, in_path);
        if (n < 7 || kind[0] == '#' || (strcmp(kind, "typed") && strcmp(kind, "lift")))
            continue;
        sk_typed_job job;
        job.name = name;
        job.dxil_path = dxil;
        job.in_path = in_path;
        job.format = format;
        job.element_bytes = element_bytes;
        job.count = count;
        job.lift = !strcmp(kind, "lift");
        jobs.push_back(job);
    }
    fclose(f);
    return !jobs.empty();
}

static bool sk_run_typed(ID3D12Device* dev, ID3D12RootSignature* rootsig, ID3D12RootSignature* typed_rootsig,
                         ID3D12CommandQueue* queue, ID3D12Fence* fence, HANDLE ev, UINT64* fence_value,
                         const sk_typed_job& job, const char* out_dir)
{
    std::vector<uint8_t> dxil;
    std::vector<uint8_t> payload;
    if (!sk_read_file(job.dxil_path.c_str(), dxil)) { sk_printf("pgpu: FAIL read cs %s", job.dxil_path.c_str()); return false; }
    if (!sk_read_file(job.in_path.c_str(), payload)) { sk_printf("pgpu: FAIL read in %s", job.in_path.c_str()); return false; }
    const UINT in_bytes = job.element_bytes * job.count;
    const UINT out_bytes = job.count * 16u;
    if (payload.size() < in_bytes) { sk_printf("pgpu: FAIL %s payload %u < %u", job.name.c_str(), (unsigned)payload.size(), in_bytes); return false; }

    D3D12_HEAP_PROPERTIES upload_hp;
    memset(&upload_hp, 0, sizeof(upload_hp));
    upload_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC in_desc = sk_buffer_desc(in_bytes);
    ID3D12Resource* in_buf = nullptr;
    HRESULT hr = dev->CreateCommittedResource(&upload_hp, D3D12_HEAP_FLAG_NONE, &in_desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                             nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&in_buf));
    if (FAILED(hr)) { sk_fail(("in buffer " + job.name).c_str(), hr); return false; }
    void* in_map = nullptr;
    hr = in_buf->Map(0, nullptr, &in_map);
    if (FAILED(hr)) { sk_fail(("map in " + job.name).c_str(), hr); in_buf->Release(); return false; }
    memcpy(in_map, payload.data(), in_bytes);
    in_buf->Unmap(0, nullptr);

    ID3D12DescriptorHeap* heap = nullptr;
    D3D12_GPU_DESCRIPTOR_HANDLE heap_gpu = {};
    if (!job.lift)
    {
        D3D12_DESCRIPTOR_HEAP_DESC hd;
        memset(&hd, 0, sizeof(hd));
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 1;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        hr = dev->CreateDescriptorHeap(&hd, IID_ID3D12DescriptorHeap, reinterpret_cast<void**>(&heap));
        if (FAILED(hr)) { sk_fail(("srv heap " + job.name).c_str(), hr); in_buf->Release(); return false; }
        D3D12_SHADER_RESOURCE_VIEW_DESC srv;
        memset(&srv, 0, sizeof(srv));
        srv.Format = static_cast<DXGI_FORMAT>(job.format);
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.FirstElement = 0;
        srv.Buffer.NumElements = job.count;
        srv.Buffer.StructureByteStride = 0;
        srv.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
        dev->CreateShaderResourceView(in_buf, &srv, heap->GetCPUDescriptorHandleForHeapStart());
        heap_gpu = heap->GetGPUDescriptorHandleForHeapStart();
    }

    D3D12_HEAP_PROPERTIES defhp;
    memset(&defhp, 0, sizeof(defhp));
    defhp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_HEAP_PROPERTIES rbhp;
    memset(&rbhp, 0, sizeof(rbhp));
    rbhp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC out_desc = sk_buffer_desc(out_bytes);
    ID3D12Resource* out_buf = nullptr;
    hr = dev->CreateCommittedResource(&defhp, D3D12_HEAP_FLAG_NONE, &out_desc, D3D12_RESOURCE_STATE_COMMON,
                                      nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&out_buf));
    if (FAILED(hr)) { sk_fail(("out buffer " + job.name).c_str(), hr); heap->Release(); in_buf->Release(); return false; }
    ID3D12Resource* rb = nullptr;
    hr = dev->CreateCommittedResource(&rbhp, D3D12_HEAP_FLAG_NONE, &out_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                      nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&rb));
    if (FAILED(hr)) { sk_fail(("readback " + job.name).c_str(), hr); out_buf->Release(); heap->Release(); in_buf->Release(); return false; }

    D3D12_COMPUTE_PIPELINE_STATE_DESC cs;
    memset(&cs, 0, sizeof(cs));
    cs.pRootSignature = job.lift ? rootsig : typed_rootsig;
    cs.CS.pShaderBytecode = dxil.data();
    cs.CS.BytecodeLength = dxil.size();
    ID3D12PipelineState* pso = nullptr;
    hr = dev->CreateComputePipelineState(&cs, IID_ID3D12PipelineState, reinterpret_cast<void**>(&pso));
    if (FAILED(hr))
    {
        sk_fail(("cs pso " + job.name).c_str(), hr);
        rb->Release(); out_buf->Release(); heap->Release(); in_buf->Release();
        return false;
    }

    ID3D12CommandAllocator* alloc = nullptr;
    hr = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator, reinterpret_cast<void**>(&alloc));
    if (FAILED(hr)) { sk_fail("CreateCommandAllocator", hr); return false; }
    ID3D12GraphicsCommandList* list = nullptr;
    hr = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, IID_ID3D12GraphicsCommandList,
                                reinterpret_cast<void**>(&list));
    if (FAILED(hr)) { sk_fail("CreateCommandList", hr); return false; }
    D3D12_RESOURCE_BARRIER b_in = sk_transition(out_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    list->ResourceBarrier(1, &b_in);
    if (job.lift)
    {
        list->SetComputeRootSignature(rootsig);
        list->SetPipelineState(pso);
        list->SetComputeRootUnorderedAccessView(0, out_buf->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(1, in_buf->GetGPUVirtualAddress());
    }
    else
    {
        list->SetDescriptorHeaps(1, &heap);
        list->SetComputeRootSignature(typed_rootsig);
        list->SetPipelineState(pso);
        list->SetComputeRootDescriptorTable(0, heap_gpu);
        list->SetComputeRootUnorderedAccessView(1, out_buf->GetGPUVirtualAddress());
    }
    list->Dispatch((job.count + 63u) / 64u, 1, 1);
    D3D12_RESOURCE_BARRIER b_out = sk_transition(out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(1, &b_out);
    list->CopyBufferRegion(rb, 0, out_buf, 0, out_bytes);
    hr = list->Close();
    if (FAILED(hr)) { sk_fail("Close", hr); return false; }

    LARGE_INTEGER t0, t1, freq;
    QueryPerformanceCounter(&t0);
    queue->ExecuteCommandLists(1, reinterpret_cast<ID3D12CommandList* const*>(&list));
    (*fence_value)++;
    if (FAILED(queue->Signal(fence, *fence_value))) { sk_printf("pgpu: FAIL Signal"); return false; }
    if (FAILED(fence->SetEventOnCompletion(*fence_value, ev))) { sk_printf("pgpu: FAIL SetEventOnCompletion"); return false; }
    DWORD wait = WaitForSingleObject(ev, 50000);
    QueryPerformanceCounter(&t1);
    QueryPerformanceFrequency(&freq);
    bool ok = wait == WAIT_OBJECT_0;
    if (!ok)
        sk_printf("pgpu: FAIL fence wait=%lu job=%s", wait, job.name.c_str());
    else
    {
        void* map = nullptr;
        D3D12_RANGE read_range = { 0, out_bytes };
        hr = rb->Map(0, &read_range, &map);
        if (FAILED(hr))
        {
            sk_fail(("map " + job.name).c_str(), hr);
            ok = false;
        }
        else
        {
            std::string out_path = std::string(out_dir) + "/" + job.name + ".bin";
            FILE* fout = fopen(out_path.c_str(), "wb");
            if (fout)
            {
                fwrite(map, 1, out_bytes, fout);
                fclose(fout);
                sk_printf("pgpu: typed %s elements=%u fmt=%u elem=%u wall=%.2f ms",
                          job.name.c_str(), job.count, job.format, job.element_bytes,
                          (t1.QuadPart - t0.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart));
            }
            else
            {
                sk_printf("pgpu: FAIL fopen %s", out_path.c_str());
                ok = false;
            }
            rb->Unmap(0, nullptr);
        }
    }
    list->Release();
    alloc->Release();
    pso->Release();
    rb->Release();
    out_buf->Release();
    if (heap)
        heap->Release();
    in_buf->Release();
    return ok;
}

static const UINT SK_PS_DIM = 8;
static const UINT SK_PS_ROW = 256;


static bool sk_run_pixel(ID3D12Device* dev, ID3D12RootSignature* rootsig, ID3D12Resource* mem_buf,
                         ID3D12CommandQueue* queue, ID3D12Fence* fence, HANDLE ev, UINT64* fence_value,
                         const sk_job& job, const char* out_dir)
{
    std::vector<uint8_t> vs;
    std::vector<uint8_t> ps;
    if (!sk_read_file(job.vs_path.c_str(), vs)) { sk_printf("pgpu: FAIL read vs %s", job.vs_path.c_str()); return false; }
    if (!sk_read_file(job.gs_path.c_str(), ps)) { sk_printf("pgpu: FAIL read ps %s", job.gs_path.c_str()); return false; }
    const UINT targets = job.stride_words / 4;
    if (!targets || targets > 8) { sk_printf("pgpu: FAIL %s target count %u", job.name.c_str(), targets); return false; }

    D3D12_HEAP_PROPERTIES defhp;
    memset(&defhp, 0, sizeof(defhp));
    defhp.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_HEAP_PROPERTIES rbhp;
    memset(&rbhp, 0, sizeof(rbhp));
    rbhp.Type = D3D12_HEAP_TYPE_READBACK;

    D3D12_DESCRIPTOR_HEAP_DESC hd;
    memset(&hd, 0, sizeof(hd));
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = targets;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    ID3D12DescriptorHeap* heap = nullptr;
    HRESULT hr = dev->CreateDescriptorHeap(&hd, IID_ID3D12DescriptorHeap, reinterpret_cast<void**>(&heap));
    if (FAILED(hr)) { sk_fail(("rtv heap " + job.name).c_str(), hr); return false; }
    const UINT desc_size = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();

    D3D12_RESOURCE_DESC td;
    memset(&td, 0, sizeof(td));
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = SK_PS_DIM;
    td.Height = SK_PS_DIM;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    td.SampleDesc.Count = 1;
    td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    ID3D12Resource* rt[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (UINT n = 0; n < targets; n++)
    {
        hr = dev->CreateCommittedResource(&defhp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                          IID_ID3D12Resource, reinterpret_cast<void**>(&rt[n]));
        if (FAILED(hr)) { sk_fail(("rt " + job.name).c_str(), hr); heap->Release(); return false; }
        D3D12_CPU_DESCRIPTOR_HANDLE h = cpu;
        h.ptr += n * desc_size;
        dev->CreateRenderTargetView(rt[n], nullptr, h);
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc;
    memset(&pso_desc, 0, sizeof(pso_desc));
    pso_desc.pRootSignature = rootsig;
    pso_desc.VS.pShaderBytecode = vs.data();
    pso_desc.VS.BytecodeLength = vs.size();
    pso_desc.PS.pShaderBytecode = ps.data();
    pso_desc.PS.BytecodeLength = ps.size();
    pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso_desc.SampleMask = 0xFFFFFFFFu;
    pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso_desc.DepthStencilState.DepthEnable = FALSE;
    pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    pso_desc.DepthStencilState.StencilEnable = FALSE;
    pso_desc.DepthStencilState.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    pso_desc.DepthStencilState.BackFace = pso_desc.DepthStencilState.FrontFace;
    pso_desc.InputLayout.NumElements = 0;
    pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_desc.NumRenderTargets = targets;
    for (UINT n = 0; n < targets; n++)
        pso_desc.RTVFormats[n] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    pso_desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
    pso_desc.SampleDesc.Count = 1;
    ID3D12PipelineState* pso = nullptr;
    hr = dev->CreateGraphicsPipelineState(&pso_desc, IID_ID3D12PipelineState, reinterpret_cast<void**>(&pso));
    if (FAILED(hr))
    {
        sk_fail(("pso " + job.name).c_str(), hr);
        for (UINT n = 0; n < targets; n++) rt[n]->Release();
        heap->Release();
        return false;
    }

    const UINT copy_bytes = targets * SK_PS_ROW * SK_PS_DIM;
    D3D12_RESOURCE_DESC cd = sk_buffer_desc(copy_bytes);
    ID3D12Resource* cbuf = nullptr;
    hr = dev->CreateCommittedResource(&defhp, D3D12_HEAP_FLAG_NONE, &cd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                      IID_ID3D12Resource, reinterpret_cast<void**>(&cbuf));
    if (FAILED(hr)) { sk_fail(("copy buffer " + job.name).c_str(), hr); return false; }
    ID3D12Resource* rb = nullptr;
    hr = dev->CreateCommittedResource(&rbhp, D3D12_HEAP_FLAG_NONE, &cd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                      IID_ID3D12Resource, reinterpret_cast<void**>(&rb));
    if (FAILED(hr)) { sk_fail(("readback " + job.name).c_str(), hr); return false; }

    ID3D12CommandAllocator* alloc = nullptr;
    dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator, reinterpret_cast<void**>(&alloc));
    ID3D12GraphicsCommandList* list = nullptr;
    dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, IID_ID3D12GraphicsCommandList, reinterpret_cast<void**>(&list));

    D3D12_RESOURCE_BARRIER bar[8];
    for (UINT n = 0; n < targets; n++)
        bar[n] = sk_transition(rt[n], D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
    list->ResourceBarrier(targets, bar);
    list->OMSetRenderTargets(targets, &cpu, TRUE, nullptr);
    D3D12_VIEWPORT vp;
    memset(&vp, 0, sizeof(vp));
    vp.Width = static_cast<float>(SK_PS_DIM);
    vp.Height = static_cast<float>(SK_PS_DIM);
    vp.MaxDepth = 1.0f;
    list->RSSetViewports(1, &vp);
    D3D12_RECT sc = {0, 0, static_cast<LONG>(SK_PS_DIM), static_cast<LONG>(SK_PS_DIM)};
    list->RSSetScissorRects(1, &sc);
    list->SetGraphicsRootSignature(rootsig);
    list->SetPipelineState(pso);
    if (mem_buf)
        list->SetGraphicsRootShaderResourceView(1, mem_buf->GetGPUVirtualAddress());
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list->DrawInstanced(3, 1, 0, 0);
    for (UINT n = 0; n < targets; n++)
        bar[n] = sk_transition(rt[n], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    list->ResourceBarrier(targets, bar);
    for (UINT n = 0; n < targets; n++)
    {
        D3D12_TEXTURE_COPY_LOCATION src;
        memset(&src, 0, sizeof(src));
        src.pResource = rt[n];
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst;
        memset(&dst, 0, sizeof(dst));
        dst.pResource = cbuf;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint.Offset = static_cast<UINT64>(n) * SK_PS_ROW * SK_PS_DIM;
        dst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        dst.PlacedFootprint.Footprint.Width = SK_PS_DIM;
        dst.PlacedFootprint.Footprint.Height = SK_PS_DIM;
        dst.PlacedFootprint.Footprint.Depth = 1;
        dst.PlacedFootprint.Footprint.RowPitch = SK_PS_ROW;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    list->CopyBufferRegion(rb, 0, cbuf, 0, copy_bytes);
    hr = list->Close();
    if (FAILED(hr)) { sk_fail(("close " + job.name).c_str(), hr); return false; }

    queue->ExecuteCommandLists(1, reinterpret_cast<ID3D12CommandList* const*>(&list));
    (*fence_value)++;
    queue->Signal(fence, *fence_value);
    fence->SetEventOnCompletion(*fence_value, ev);
    WaitForSingleObject(ev, 50000);

    bool ok = false;
    void* map = nullptr;
    D3D12_RANGE range = {0, copy_bytes};
    if (SUCCEEDED(rb->Map(0, &range, &map)))
    {
        std::string out_path = std::string(out_dir) + "/" + job.name + ".bin";
        FILE* fout = fopen(out_path.c_str(), "wb");
        if (fout)
        {
            for (UINT n = 0; n < targets; n++)
                fwrite(static_cast<uint8_t*>(map) + static_cast<size_t>(n) * SK_PS_ROW * SK_PS_DIM, 1, 16, fout);
            fclose(fout);
            sk_printf("pgpu: ps job %s targets=%u wrote %s", job.name.c_str(), targets, out_path.c_str());
            ok = true;
        }
        else
        {
            sk_printf("pgpu: FAIL fopen %s", out_path.c_str());
        }
        rb->Unmap(0, nullptr);
    }
    list->Release();
    alloc->Release();
    cbuf->Release();
    rb->Release();
    pso->Release();
    heap->Release();
    for (UINT n = 0; n < targets; n++)
        rt[n]->Release();
    return ok;
}


int main(int argc, char** argv)
{
    const char* jobs_path = nullptr;
    const char* typed_path = nullptr;
    const char* indices_path = nullptr;
    const char* out_dir = nullptr;
    const char* mem_path = nullptr;
    UINT feature_level = 12;
    for (int i = 1; i + 1 < argc; i += 2)
    {
        if (!strcmp(argv[i], "--jobs")) jobs_path = argv[i + 1];
        else if (!strcmp(argv[i], "--typed")) typed_path = argv[i + 1];
        else if (!strcmp(argv[i], "--indices")) indices_path = argv[i + 1];
        else if (!strcmp(argv[i], "--out-dir")) out_dir = argv[i + 1];
        else if (!strcmp(argv[i], "--mem")) mem_path = argv[i + 1];
        else if (!strcmp(argv[i], "--fl")) feature_level = static_cast<UINT>(strtoul(argv[i + 1], nullptr, 10));
        else { sk_printf("pgpu: FAIL unknown arg %s", argv[i]); return 2; }
    }
    if (!out_dir || (!typed_path && (!jobs_path || !indices_path)))
    {
        sk_printf("pgpu: usage parity_gpu.exe --jobs <manifest> --indices <u32le> --out-dir <dir> [--mem <bytes>] [--fl 11|12]");
        sk_printf("pgpu:        parity_gpu.exe --typed <manifest> --out-dir <dir>");
        return 2;
    }
    std::vector<sk_typed_job> typed_jobs;
    if (typed_path && !sk_load_typed_jobs(typed_path, typed_jobs)) { sk_printf("pgpu: FAIL no typed jobs in %s", typed_path); return 3; }
    std::vector<sk_job> jobs;
    std::vector<uint8_t> index_bytes;
    size_t vertex_count = 0;
    UINT ib_bytes = 0;
    UINT index_count = 0;
    if (!typed_path)
    {
    if (!sk_load_jobs(jobs_path, jobs)) { sk_printf("pgpu: FAIL no jobs in %s", jobs_path); return 3; }
    if (!sk_read_file(indices_path, index_bytes)) { sk_printf("pgpu: FAIL read indices %s", indices_path); return 3; }
    vertex_count = index_bytes.size() / sizeof(uint32_t);
    if (!vertex_count || (vertex_count % 3) != 0)
    {
        sk_printf("pgpu: FAIL %u indices not a multiple of 3", static_cast<unsigned>(vertex_count));
        return 3;
    }
    ib_bytes = static_cast<UINT>(vertex_count * sizeof(uint32_t));
    index_count = static_cast<UINT>(vertex_count);
    }

    ID3D12Device* dev = nullptr;
    HRESULT hr = D3D12CreateDevice(nullptr, feature_level >= 12 ? D3D_FEATURE_LEVEL_12_0 : D3D_FEATURE_LEVEL_11_0,
                                   IID_ID3D12Device, reinterpret_cast<void**>(&dev));
    if (FAILED(hr)) { sk_fail("D3D12CreateDevice", hr); return 4; }
    D3D12_FEATURE_DATA_D3D12_OPTIONS opts;
    memset(&opts, 0, sizeof(opts));
    if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts))))
        sk_printf("pgpu: device resource_binding_tier=%d double_precision_math=%d",
                  static_cast<int>(opts.ResourceBindingTier), static_cast<int>(opts.DoublePrecisionFloatShaderOps));

    D3D12_ROOT_PARAMETER params[2];
    memset(params, 0, sizeof(params));
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].Descriptor.ShaderRegister = 0;
    params[1].Descriptor.RegisterSpace = 0;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC rs_desc;
    memset(&rs_desc, 0, sizeof(rs_desc));
    rs_desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
    rs_desc.Desc_1_0.NumParameters = 2;
    rs_desc.Desc_1_0.pParameters = params;
    rs_desc.Desc_1_0.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ID3DBlob* rs_blob = nullptr;
    hr = D3D12SerializeVersionedRootSignature(&rs_desc, &rs_blob, nullptr);
    if (FAILED(hr)) { sk_fail("D3D12SerializeVersionedRootSignature", hr); return 5; }
    ID3D12RootSignature* rootsig = nullptr;
    hr = dev->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(), IID_ID3D12RootSignature,
                                  reinterpret_cast<void**>(&rootsig));
    rs_blob->Release();
    if (FAILED(hr)) { sk_fail("CreateRootSignature", hr); return 5; }

    ID3D12RootSignature* typed_rootsig = nullptr;
    if (typed_path)
    {
        D3D12_DESCRIPTOR_RANGE range;
        memset(&range, 0, sizeof(range));
        range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        range.NumDescriptors = 1;
        range.BaseShaderRegister = 0;
        range.RegisterSpace = 0;
        range.OffsetInDescriptorsFromTableStart = 0;
        D3D12_ROOT_PARAMETER tparams[2];
        memset(tparams, 0, sizeof(tparams));
        tparams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        tparams[0].DescriptorTable.NumDescriptorRanges = 1;
        tparams[0].DescriptorTable.pDescriptorRanges = &range;
        tparams[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        tparams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        tparams[1].Descriptor.ShaderRegister = 0;
        tparams[1].Descriptor.RegisterSpace = 0;
        tparams[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC trs;
        memset(&trs, 0, sizeof(trs));
        trs.Version = D3D_ROOT_SIGNATURE_VERSION_1_0;
        trs.Desc_1_0.NumParameters = 2;
        trs.Desc_1_0.pParameters = tparams;
        trs.Desc_1_0.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
        ID3DBlob* trs_blob = nullptr;
        hr = D3D12SerializeVersionedRootSignature(&trs, &trs_blob, nullptr);
        if (FAILED(hr)) { sk_fail("D3D12SerializeVersionedRootSignature(typed)", hr); return 5; }
        hr = dev->CreateRootSignature(0, trs_blob->GetBufferPointer(), trs_blob->GetBufferSize(), IID_ID3D12RootSignature,
                                      reinterpret_cast<void**>(&typed_rootsig));
        trs_blob->Release();
        if (FAILED(hr)) { sk_fail("CreateRootSignature(typed)", hr); return 5; }
    }

    D3D12_HEAP_PROPERTIES upload_hp;
    memset(&upload_hp, 0, sizeof(upload_hp));
    upload_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC ib_desc = sk_buffer_desc(ib_bytes);
    ID3D12Resource* ib = nullptr;
    hr = dev->CreateCommittedResource(&upload_hp, D3D12_HEAP_FLAG_NONE, &ib_desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                      nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&ib));
    if (FAILED(hr)) { sk_fail("CreateCommittedResource(ib)", hr); return 8; }
    void* ib_map = nullptr;
    hr = ib->Map(0, nullptr, &ib_map);
    if (FAILED(hr)) { sk_fail("Map(ib)", hr); return 8; }
    memcpy(ib_map, index_bytes.data(), ib_bytes);
    ib->Unmap(0, nullptr);
    D3D12_INDEX_BUFFER_VIEW ib_view;
    ib_view.BufferLocation = ib->GetGPUVirtualAddress();
    ib_view.SizeInBytes = ib_bytes;
    ib_view.Format = DXGI_FORMAT_R32_UINT;

    ID3D12Resource* mem_buf = nullptr;
    if (mem_path)
    {
        std::vector<uint8_t> mem_bytes;
        if (!sk_read_file(mem_path, mem_bytes) || (mem_bytes.size() % 4) != 0)
        {
            sk_printf("pgpu: FAIL read mem %s", mem_path);
            return 3;
        }
        D3D12_RESOURCE_DESC mem_desc = sk_buffer_desc(mem_bytes.size());
        hr = dev->CreateCommittedResource(&upload_hp, D3D12_HEAP_FLAG_NONE, &mem_desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                          nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&mem_buf));
        if (FAILED(hr)) { sk_fail("CreateCommittedResource(mem)", hr); return 8; }
        void* mem_map = nullptr;
        hr = mem_buf->Map(0, nullptr, &mem_map);
        if (FAILED(hr)) { sk_fail("Map(mem)", hr); return 8; }
        memcpy(mem_map, mem_bytes.data(), mem_bytes.size());
        mem_buf->Unmap(0, nullptr);
        sk_printf("pgpu: mem window %u bytes", static_cast<unsigned>(mem_bytes.size()));
    }

    ID3D12CommandQueue* queue = nullptr;
    D3D12_COMMAND_QUEUE_DESC qdesc;
    memset(&qdesc, 0, sizeof(qdesc));
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    hr = dev->CreateCommandQueue(&qdesc, IID_ID3D12CommandQueue, reinterpret_cast<void**>(&queue));
    if (FAILED(hr)) { sk_fail("CreateCommandQueue", hr); return 7; }
    ID3D12Fence* fence = nullptr;
    hr = dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_ID3D12Fence, reinterpret_cast<void**>(&fence));
    if (FAILED(hr)) { sk_fail("CreateFence", hr); return 9; }
    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!ev) { sk_printf("pgpu: FAIL CreateEvent err=%lu", GetLastError()); return 9; }

    UINT64 fence_value = 0;
    if (typed_path)
    {
        int typed_failed = 0;
        for (size_t j = 0; j < typed_jobs.size(); j++)
            if (!sk_run_typed(dev, rootsig, typed_rootsig, queue, fence, ev, &fence_value, typed_jobs[j], out_dir))
                typed_failed++;
        sk_printf("pgpu: done typed=%u failed=%d", static_cast<unsigned>(typed_jobs.size()), typed_failed);
        return typed_failed ? 1 : 0;
    }
    int failed_jobs = 0;
    for (size_t j = 0; j < jobs.size(); j++)
    {
        sk_job& job = jobs[j];
        if (job.pixel)
        {
            if (!sk_run_pixel(dev, rootsig, mem_buf, queue, fence, ev, &fence_value, job, out_dir))
                failed_jobs++;
            continue;
        }
        std::vector<uint8_t> vs;
        std::vector<uint8_t> gs;
        if (!sk_read_file(job.vs_path.c_str(), vs)) { sk_printf("pgpu: FAIL read vs %s", job.vs_path.c_str()); return 3; }
        if (!sk_read_file(job.gs_path.c_str(), gs)) { sk_printf("pgpu: FAIL read gs %s", job.gs_path.c_str()); return 3; }
        const UINT out_bytes = static_cast<UINT>(vertex_count * job.stride_words * sizeof(uint32_t));

        D3D12_GRAPHICS_PIPELINE_STATE_DESC pso_desc;
        memset(&pso_desc, 0, sizeof(pso_desc));
        pso_desc.pRootSignature = rootsig;
        pso_desc.VS.pShaderBytecode = vs.data();
        pso_desc.VS.BytecodeLength = vs.size();
        pso_desc.GS.pShaderBytecode = gs.data();
        pso_desc.GS.BytecodeLength = gs.size();
        pso_desc.BlendState.AlphaToCoverageEnable = FALSE;
        pso_desc.BlendState.IndependentBlendEnable = FALSE;
        pso_desc.BlendState.RenderTarget[0].BlendEnable = FALSE;
        pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        pso_desc.SampleMask = 0xFFFFFFFFu;
        pso_desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        pso_desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pso_desc.RasterizerState.DepthClipEnable = TRUE;
        pso_desc.DepthStencilState.DepthEnable = FALSE;
        pso_desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        pso_desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        pso_desc.DepthStencilState.StencilEnable = FALSE;
        pso_desc.DepthStencilState.FrontFace.StencilFailOp = D3D12_STENCIL_OP_KEEP;
        pso_desc.DepthStencilState.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_KEEP;
        pso_desc.DepthStencilState.FrontFace.StencilPassOp = D3D12_STENCIL_OP_KEEP;
        pso_desc.DepthStencilState.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        pso_desc.DepthStencilState.BackFace = pso_desc.DepthStencilState.FrontFace;
        pso_desc.InputLayout.NumElements = 0;
        pso_desc.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
        pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pso_desc.NumRenderTargets = 0;
        pso_desc.SampleDesc.Count = 1;
        pso_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

        ID3D12PipelineState* pso = nullptr;
        hr = dev->CreateGraphicsPipelineState(&pso_desc, IID_ID3D12PipelineState, reinterpret_cast<void**>(&pso));
        if (FAILED(hr))
        {
            sk_fail(("pso " + job.name).c_str(), hr);
            failed_jobs++;
            continue;
        }

        ID3D12CommandAllocator* alloc = nullptr;
        hr = dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_ID3D12CommandAllocator,
                                         reinterpret_cast<void**>(&alloc));
        if (FAILED(hr)) { sk_fail("CreateCommandAllocator", hr); return 7; }
        ID3D12GraphicsCommandList* list = nullptr;
        hr = dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, pso, IID_ID3D12GraphicsCommandList,
                                    reinterpret_cast<void**>(&list));
        if (FAILED(hr)) { sk_fail("CreateCommandList", hr); return 7; }

        D3D12_HEAP_PROPERTIES default_hp;
        memset(&default_hp, 0, sizeof(default_hp));
        default_hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC out_desc = sk_buffer_desc(out_bytes);
        ID3D12Resource* out_buf = nullptr;
        hr = dev->CreateCommittedResource(&default_hp, D3D12_HEAP_FLAG_NONE, &out_desc, D3D12_RESOURCE_STATE_COMMON,
                                          nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&out_buf));
        if (FAILED(hr)) { sk_fail("CreateCommittedResource(out)", hr); return 8; }

        D3D12_HEAP_PROPERTIES rb_hp;
        memset(&rb_hp, 0, sizeof(rb_hp));
        rb_hp.Type = D3D12_HEAP_TYPE_READBACK;
        ID3D12Resource* rb = nullptr;
        hr = dev->CreateCommittedResource(&rb_hp, D3D12_HEAP_FLAG_NONE, &out_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                          nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&rb));
        if (FAILED(hr)) { sk_fail("CreateCommittedResource(rb)", hr); return 8; }

        D3D12_HEAP_PROPERTIES sent_hp;
        memset(&sent_hp, 0, sizeof(sent_hp));
        sent_hp.Type = D3D12_HEAP_TYPE_UPLOAD;
        ID3D12Resource* sent_buf = nullptr;
        hr = dev->CreateCommittedResource(&sent_hp, D3D12_HEAP_FLAG_NONE, &out_desc, D3D12_RESOURCE_STATE_GENERIC_READ,
                                          nullptr, IID_ID3D12Resource, reinterpret_cast<void**>(&sent_buf));
        if (FAILED(hr)) { sk_fail("CreateCommittedResource(sentinel)", hr); return 8; }
        void* sent_map = nullptr;
        hr = sent_buf->Map(0, nullptr, &sent_map);
        if (FAILED(hr)) { sk_fail("Map(sentinel)", hr); return 8; }
        memset(sent_map, 0xCD, out_bytes);
        sent_buf->Unmap(0, nullptr);

        D3D12_RESOURCE_BARRIER b_fill = sk_transition(out_buf, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        list->ResourceBarrier(1, &b_fill);
        list->CopyBufferRegion(out_buf, 0, sent_buf, 0, out_bytes);
        D3D12_RESOURCE_BARRIER b_in = sk_transition(out_buf, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        list->ResourceBarrier(1, &b_in);
        list->SetGraphicsRootSignature(rootsig);
        list->SetPipelineState(pso);
        list->SetGraphicsRootUnorderedAccessView(0, out_buf->GetGPUVirtualAddress());
        if (mem_buf)
            list->SetGraphicsRootShaderResourceView(1, mem_buf->GetGPUVirtualAddress());
        list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list->IASetIndexBuffer(&ib_view);
        list->DrawIndexedInstanced(index_count, 1, 0, 0, 0);
        D3D12_RESOURCE_BARRIER b_out = sk_transition(out_buf, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->ResourceBarrier(1, &b_out);
        list->CopyBufferRegion(rb, 0, out_buf, 0, out_bytes);
        hr = list->Close();
        if (FAILED(hr)) { sk_fail("Close", hr); return 9; }

        LARGE_INTEGER t0, t1, freq;
        QueryPerformanceCounter(&t0);
        queue->ExecuteCommandLists(1, reinterpret_cast<ID3D12CommandList* const*>(&list));
        fence_value++;
        if (FAILED(queue->Signal(fence, fence_value))) { sk_printf("pgpu: FAIL Signal"); return 10; }
        if (FAILED(fence->SetEventOnCompletion(fence_value, ev))) { sk_printf("pgpu: FAIL SetEventOnCompletion"); return 10; }
        DWORD wait = WaitForSingleObject(ev, 50000);
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&freq);
        if (wait != WAIT_OBJECT_0)
        {
            sk_printf("pgpu: FAIL fence wait=%lu job=%s", wait, job.name.c_str());
            failed_jobs++;
            list->Release();
            alloc->Release();
            out_buf->Release();
            rb->Release();
            pso->Release();
            continue;
        }

        void* map = nullptr;
        D3D12_RANGE read_range = { 0, out_bytes };
        hr = rb->Map(0, &read_range, &map);
        if (FAILED(hr))
        {
            sk_fail(("map " + job.name).c_str(), hr);
            failed_jobs++;
        }
        else
        {
            unsigned unwritten = 0;
            for (unsigned w = 0; w < out_bytes / 4; w++)
                if (reinterpret_cast<const unsigned*>(map)[w] == 0xCDCDCDCDu)
                    unwritten++;
            if (unwritten)
            {
                sk_printf("pgpu: FAIL %s unwritten words=%u of %u", job.name.c_str(), unwritten, out_bytes / 4);
                failed_jobs++;
            }
            std::string out_path = std::string(out_dir) + "/" + job.name + ".bin";
            FILE* fout = fopen(out_path.c_str(), "wb");
            if (fout)
            {
                fwrite(map, 1, out_bytes, fout);
                fclose(fout);
                sk_printf("pgpu: job %s words=%u wall=%.2f ms wrote %s",
                          job.name.c_str(), static_cast<unsigned>(out_bytes / 4),
                          (t1.QuadPart - t0.QuadPart) * 1000.0 / static_cast<double>(freq.QuadPart),
                          out_path.c_str());
            }
            else
            {
                sk_printf("pgpu: FAIL fopen %s", out_path.c_str());
                failed_jobs++;
            }
            rb->Unmap(0, nullptr);
        }
        list->Release();
        alloc->Release();
        sent_buf->Release();
        out_buf->Release();
        rb->Release();
        pso->Release();
    }
    sk_printf("pgpu: done jobs=%u failed=%d", static_cast<unsigned>(jobs.size()), failed_jobs);
    return failed_jobs ? 1 : 0;
}