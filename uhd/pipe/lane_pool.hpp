#pragma once
#include <vector>
#include <memory>
#include <deque>
#include <condition_variable>
#include <functional>
#include <thread>
#include <mutex>
#include <future>

// Batch lanes own their own process. Keep GPU submissions on one thread
// (including the per-thread D3D11/Vulkan context) and queue independent
// tile/entropy work. Only the lane's caller waits on CPU pool jobs.
template<class T> struct Pending : std::future<T> {
  Pending() = default;
  Pending(std::future<T>&& f):std::future<T>(std::move(f)) {}
  Pending(Pending&&) = default;
  Pending& operator=(Pending&&) = default;
  ~Pending() { if (this->valid()) this->wait(); }
};

class LanePool {
  std::mutex lock;
  std::condition_variable available;
  std::deque<std::function<void()>> todo;
  std::vector<std::thread> threads;
  bool closing=false;
public:
  explicit LanePool(int n) {
    for(int i=0;i<n;++i) threads.emplace_back([this] {
      for (;;) {
        std::unique_lock<std::mutex> guard(lock);
        available.wait(guard,[&]{return closing || !todo.empty();});
        if (todo.empty()) return;
        auto fn=std::move(todo.front());
        todo.pop_front();
        guard.unlock();
        fn();
      }
    });
  }
  ~LanePool() {
    { std::lock_guard<std::mutex> guard(lock); closing=true; }
    available.notify_all();
    for (auto& thread:threads) thread.join();
  }
  template<class F> auto submit(F f,bool urgent=false) {
    using R=std::invoke_result_t<F>;
    auto task=std::make_shared<std::packaged_task<R()>>(std::move(f));
    auto result=task->get_future();
    {
      std::lock_guard<std::mutex> guard(lock);
      auto run=[task]{(*task)();};
      if (urgent) todo.emplace_front(run); else todo.emplace_back(run);
    }
    available.notify_one();
    return result;
  }
};

// batchFine is sequential within one native process.
static std::unique_ptr<LanePool> tileQueue;
static std::unique_ptr<LanePool> gpuQueue;
template<class F> auto schedule(F f,bool urgent=false) {
  if (!tileQueue) return std::async(std::launch::async,std::move(f));
  return tileQueue->submit(std::move(f),urgent);
}
