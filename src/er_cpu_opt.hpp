// Surgical CPU optimization hooks for Elden Ring engine hotspots.
// Currently optimizes the parallel linked-list job dispatcher (0x1AAEE90 in ER 2.7.2.0), turning its
// O(N^2) walk-from-head-per-job loop and single-item lock-xadd storm into an O(N) cursor walk with
// adaptive chunk claiming — zero game struct changes and live-toggleable at runtime.
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstdint>
#include <string>

namespace erdlss {

class ErCpuOpt {
 public:
  // Matches ER's std::list<JobEntry> node layout verified at eldenring.exe+0x1AAEE90:
  //   [node + 0x00] = next pointer
  //   [node + 0x50] = Job* (executed via vtable[2](job, *ctx_arg))
  struct ListNode {
    ListNode* next = nullptr;
    uint8_t pad[0x48] = {};
    void* job = nullptr;
  };
  static_assert(offsetof(ListNode, next) == 0x00);
  static_assert(offsetof(ListNode, job) == 0x50);

  // Matches ER's list container layout verified at eldenring.exe+0x1AAEE90:
  //   [list + 0x10] = sentinel head node (element 0 is head->next)
  //   [list + 0x18] = element count
  struct ListCtx {
    uint8_t pad[0x10] = {};
    ListNode* head = nullptr;
    uint64_t size = 0;
  };
  static_assert(offsetof(ListCtx, head) == 0x10);
  static_assert(offsetof(ListCtx, size) == 0x18);

  struct Stats {
    uint64_t calls = 0;
    uint64_t jobs = 0;
    uint64_t hops_saved = 0;
  };

  // Scans executable PE sections of `module` (null = current process executable) for the unique
  // parallel list-job loop signature (0 if not found or ambiguous).
  static uintptr_t FindParallelListJobTarget(const uint8_t* module = nullptr);

  // Installs the hook on the current process executable.
  bool Install(bool initially_enabled, const uint8_t* module = nullptr);

  // Installs the hook against an explicit function pointer (for standalone unit tests).
  bool InstallAt(uintptr_t target, bool initially_enabled);

  // Disables and removes the hook.
  void Remove();

  static void SetEnabled(bool enabled);
  static bool Enabled();

  bool installed() const { return installed_.load(std::memory_order_acquire); }
  const std::string& status() const { return status_; }

  static Stats GetStats();
  static void ResetStats();

 private:
  static void __fastcall DetourRunListJobs(void* self, const ListCtx* list, void** ctx_arg, long* counter);

  std::atomic<bool> installed_{false};
  void* target_ = nullptr;
  std::string status_ = "not initialized";
};

}  // namespace erdlss
