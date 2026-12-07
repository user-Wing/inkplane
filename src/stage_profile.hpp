#pragma once
#include <atomic>
#include <thread>
#include "activity.hpp"

// Diagnostic build only. Each active job publishes its innermost phase.
// Sampling avoids reading the clock for every tiny transform or checkpoint.
enum class Phase { Idle, Partition, Prediction, Forward, Quant, Coeff, Inverse, State, Recon, Filter, Count };
struct alignas(64) JobPhase { std::atomic<Phase> value{Phase::Idle}; };
inline thread_local JobPhase* currentJob = nullptr;

struct PhaseScope {
  Phase old;
  explicit PhaseScope(Phase next) {
    if (currentJob) {
      old = currentJob->value.load(std::memory_order_relaxed);
      currentJob->value.store(next,std::memory_order_relaxed);
    }
  }
  ~PhaseScope() { if (currentJob) currentJob->value.store(old,std::memory_order_relaxed); }
};

struct ActiveJob {
  explicit ActiveJob(JobPhase& slot) {
    currentJob = &slot;
    slot.value.store(Phase::Partition,std::memory_order_relaxed);
  }
  ~ActiveJob() {
    currentJob->value.store(Phase::Idle,std::memory_order_relaxed);
    currentJob = nullptr;
  }
};

struct StageSampler {
  std::vector<JobPhase> jobs;
  std::array<double,size_t(Phase::Count)> ms{};
  size_t samples = 0;
  std::atomic<bool> done{false};
  std::thread thread;
  explicit StageSampler(size_t count) : jobs(count), thread([this] {
    auto last = FrameClock::now();
    while (!done.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      const auto now = FrameClock::now();
      const double dt = std::chrono::duration<double,std::milli>(now-last).count();
      last = now;
      for (auto& job:jobs) ms[size_t(job.value.load(std::memory_order_relaxed))] += dt;
      ++samples;
    }
  }) {}
  void finish() {
    done.store(true,std::memory_order_relaxed);
    if (thread.joinable()) thread.join();
  }
  ~StageSampler() { finish(); }
};
