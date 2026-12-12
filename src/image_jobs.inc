struct Rect {
  int x, y, w, h;
};

struct Job {
  Rect rect;
  int component;
  V bitstream;
  vector<uint8_t> edges;
  int edgeW=0,compactQ=0;
};

template<class Work>
void runJobs(vector<Job>& jobs, int n, Work work, int first=0, int count=-1) {
  const bool whole=count<0;
  if (whole) count=int(jobs.size());
  atomic<size_t> next{0};
  auto worker = [&] {
    for (size_t k; (k = next.fetch_add(1, memory_order_relaxed)) < size_t(count);)
      // Start both whole chroma planes early. The wire stays in tile order.
      work(jobs[whole ? (k+jobs.size()-2)%jobs.size() : first+k]);
  };
  vector<future<void>> pool;
  for (int i = 1; i < min(n,count); ++i) pool.push_back(async(launch::async, worker));
  worker();
  for (auto& item : pool) item.get();
}
