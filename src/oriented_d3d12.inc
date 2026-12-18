// The front end has already read back the proposals. Reuse its upload, output
// and readback heaps; only overwrite the now unused chroma part of the source.
bool orientedSums12(FrontTimes& times,const uint8_t* recon,int w,int h,int weight,OrientedSums& sums) {
  if (!times.sourceId) return false;
  std::unique_lock<std::mutex> guard(queueLock,std::try_to_lock);
  if (!guard || times.sourceId!=sourceGeneration) return false;
  auto& s=d12;
  if (!s.orientedPipeline) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature=s.root.Get();
    pd.CS={orientedFitShader,sizeof(orientedFitShader)};
    if (FAILED(s.d12->CreateComputePipelineState(&pd,IID_PPV_ARGS(&s.orientedPipeline)))) return false;
    pd.CS={orientedReduceShader,sizeof(orientedReduceShader)};
    if (FAILED(s.d12->CreateComputePipelineState(&pd,IID_PPV_ARGS(&s.reducePipeline)))) {
      s.orientedPipeline.Reset();
      return false;
    }
  }
  const size_t n=size_t(w)*h, offset=packedYStart(n), bytes=packedYBytes(n);
  auto* packed=static_cast<uint32_t*>(s.mappedUpload);
  const auto sample=[&](size_t i) {return uint32_t(recon[2*i])|(uint32_t(recon[2*i+1])<<8);};
  size_t i=0;
  for (;i+2<n;i+=3) *packed++=sample(i)|(sample(i+1)<<10)|(sample(i+2)<<20);
  if (i<n) *packed=sample(i)|(i+1<n ? sample(i+1)<<10 : 0);

  auto* cmd=s.list.Get();
  check(s.allocator->Reset(),"Reset fit allocator");
  check(cmd->Reset(s.allocator.Get(),s.orientedPipeline.Get()),"Reset fit list");
  auto* input=s.localSource.Get();
  cmd->CopyBufferRegion(input,offset,s.upload.Get(),0,bytes);
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Transition={input,D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,D3D12_RESOURCE_STATE_COPY_DEST,
                      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
  cmd->ResourceBarrier(1,&barrier);
  cmd->SetComputeRootSignature(s.root.Get());
  cmd->SetComputeRootShaderResourceView(0,input->GetGPUVirtualAddress());
  cmd->SetComputeRootShaderResourceView(4,input->GetGPUVirtualAddress()+offset);
  cmd->SetComputeRootUnorderedAccessView(1,s.output->GetGPUVirtualAddress());
  const UINT args[]={UINT(w),UINT(h),UINT(weight),UINT(fitGroups)};
  cmd->SetComputeRoot32BitConstants(2,4,args,0);
  cmd->EndQuery(s.ticks.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0);
  cmd->Dispatch(UINT(fitGroups),1,1);
  D3D12_RESOURCE_BARRIER order{};
  order.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
  order.UAV.pResource=s.output.Get();
  cmd->ResourceBarrier(1,&order);
  cmd->SetPipelineState(s.reducePipeline.Get());
  cmd->Dispatch((32*33+63)/64,1,1);
  cmd->EndQuery(s.ticks.Get(),D3D12_QUERY_TYPE_TIMESTAMP,1);
  barrier.Transition={s.output.Get(),D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE};
  cmd->ResourceBarrier(1,&barrier);
  cmd->CopyBufferRegion(s.staging.Get(),0,s.output.Get(),0,fitResultBytes);
  cmd->ResolveQueryData(s.ticks.Get(),D3D12_QUERY_TYPE_TIMESTAMP,0,2,s.staging.Get(),fitResultBytes);
  check(cmd->Close(),"Close fit list");
  ID3D12CommandList* lists[]={cmd};
  s.queue->ExecuteCommandLists(1,lists);
  check(s.queue->Signal(s.fence.Get(),++s.serial),"Signal fit");
  auto start=FrameClock::now();
  check(s.fence->SetEventOnCompletion(s.serial,nullptr),"Wait for fit fence");
  check(s.d12->GetDeviceRemovedReason(),"D3D12 fit device");
  times.orientedWait=msSince(start);
  UINT64 ticks[2];
  D3D12_RANGE range{0,fitResultBytes+sizeof(ticks)},noWrite{};
  void* ptr=nullptr;
  check(s.staging->Map(0,&range,&ptr),"Map fit result");
  std::memcpy(sums,ptr,fitResultBytes);
  std::memcpy(ticks,static_cast<const uint8_t*>(ptr)+fitResultBytes,sizeof(ticks));
  s.staging->Unmap(0,&noWrite);
  times.orientedGpu=1000.0*(ticks[1]-ticks[0])/s.frequency;
  times.fitUploadBytes=bytes;
  times.fitReadBytes=fitResultBytes;
  return true;
}
