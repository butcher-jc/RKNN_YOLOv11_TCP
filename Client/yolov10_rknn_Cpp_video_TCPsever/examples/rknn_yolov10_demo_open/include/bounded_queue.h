#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>

enum class DropPolicy
{
    DROP_OLDEST = 0,
    DROP_NEWEST = 1,
};

template <typename T>
class BoundedQueue
{
public:
    BoundedQueue(size_t capacity, DropPolicy policy)
        : capacity_(capacity), policy_(policy)
    {
    }

    bool push(const T& item)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (capacity_ == 0)
        {
            ++dropped_count_;
            return false;
        }

        if (queue_.size() >= capacity_)
        {
            if (policy_ == DropPolicy::DROP_OLDEST)
            {
                queue_.pop_front();
                ++dropped_count_;
            }
            else
            {
                ++dropped_count_;
                return false;
            }
        }

        queue_.push_back(item);
        cv_.notify_one();
        return true;
    }

    bool pop(T& out, std::atomic<bool>& stop_flag)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&]() { return !queue_.empty() || stop_flag.load(); });
        if (queue_.empty())
        {
            return false;
        }
        out = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    void notify_all() { cv_.notify_all(); }

    size_t size() const
    {
        std::lock_guard<std::mutex> lk(mtx_);
        return queue_.size();
    }

    uint64_t dropped_count() const
    {
        std::lock_guard<std::mutex> lk(mtx_);
        return dropped_count_;
    }

private:
    size_t capacity_;
    DropPolicy policy_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<T> queue_;
    uint64_t dropped_count_ = 0;
};
