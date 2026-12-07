#include "duplex/front_end.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "common/dims.h"

namespace fornace_voice {

void DuplexFrontEnd::init(int sample_rate, int tick_in, int tick_out) {
  sample_rate_ = sample_rate;
  tick_in_ = tick_in;
  tick_out_ = tick_out;
  aec_.init();
  down_.init(sample_rate, kSampleRate);
  up_.init(kSampleRate, sample_rate);
  gain_.init(kSampleRate);
  block_out_.assign(static_cast<size_t>(aec_.block()), 0.0f);
  silence_.assign(static_cast<size_t>(aec_.block()), 0.0f);
  // A tick is consumed in whole AEC grains, so at most block - 1 samples are
  // carried into the next call: one tick plus one grain of capacity is exact.
  fifo_cap_ = static_cast<size_t>(tick_in_) + static_cast<size_t>(aec_.block());
  mic_fifo_.assign(fifo_cap_, 0.0f);
  far_fifo_.assign(fifo_cap_, 0.0f);
  fifo_count_ = 0;
  // The resampler appends ~470 samples per grain and one 80 ms tick drains
  // exactly 3528, so a few ticks of reserved capacity keeps every push_back off
  // the allocator for the life of the stream.
  resampled_.clear();
  resampled_.reserve(static_cast<size_t>(4 * tick_out_));
  resampled_head_ = 0;
  reset();
}

void DuplexFrontEnd::reset() {
  aec_.reset();
  down_.reset();
  up_.reset();
  gain_.reset();
  fifo_count_ = 0;
  std::fill(mic_fifo_.begin(), mic_fifo_.end(), 0.0f);
  std::fill(far_fifo_.begin(), far_fifo_.end(), 0.0f);
  resampled_.clear();
  resampled_head_ = 0;
  // Prime one grain of silence through the AEC + resampler so the first tick can
  // already emit exactly tick_out samples (the AEC grain, 512, does not divide
  // the 3840-sample tick).
  aec_.process_block(silence_.data(), silence_.data(), block_out_.data());
  down_.process(block_out_.data(), block_out_.size(), resampled_);
  aec_.reset_stats();
}

void DuplexFrontEnd::process(const float* mic, const float* far, size_t n_in,
                            std::vector<float>& user_44k) {
  if (mic == nullptr) throw std::invalid_argument("DuplexFrontEnd: null mic block");
  if (n_in != static_cast<size_t>(tick_in_)) {
    throw std::invalid_argument("DuplexFrontEnd: mic block must be exactly one tick");
  }
  const size_t B = static_cast<size_t>(aec_.block());
  if (fifo_count_ + n_in > fifo_cap_) {
    throw std::runtime_error("DuplexFrontEnd: FIFO overflow (tick larger than tick_in)");
  }
  // The carried remainder is always < B, so one tick always fits.
  std::memcpy(mic_fifo_.data() + fifo_count_, mic, sizeof(float) * n_in);
  if (far != nullptr) {
    std::memcpy(far_fifo_.data() + fifo_count_, far, sizeof(float) * n_in);
  } else {
    std::memset(far_fifo_.data() + fifo_count_, 0, sizeof(float) * n_in);
  }
  fifo_count_ += n_in;

  size_t consumed = 0;
  while (fifo_count_ - consumed >= B) {
    aec_.process_block(far_fifo_.data() + consumed, mic_fifo_.data() + consumed,
                       block_out_.data());
    down_.process(block_out_.data(), B, resampled_);
    consumed += B;
  }
  if (consumed > 0) {
    const size_t left = fifo_count_ - consumed;
    std::memmove(mic_fifo_.data(), mic_fifo_.data() + consumed, sizeof(float) * left);
    std::memmove(far_fifo_.data(), far_fifo_.data() + consumed, sizeof(float) * left);
    fifo_count_ = left;
  }

  const size_t available = resampled_.size() - resampled_head_;
  if (available < static_cast<size_t>(tick_out_)) {
    throw std::runtime_error("DuplexFrontEnd: underrun, only " + std::to_string(available) +
                             " of " + std::to_string(tick_out_) + " samples available");
  }
  user_44k.assign(resampled_.begin() + static_cast<long>(resampled_head_),
                  resampled_.begin() + static_cast<long>(resampled_head_ + tick_out_));
  resampled_head_ += static_cast<size_t>(tick_out_);
  // The resampler only appends: move the unread tail back to the front once the
  // head has grown past one tick, which keeps size() + one tick of appends well
  // inside the reserved capacity.
  if (resampled_head_ >= static_cast<size_t>(tick_out_)) {
    const size_t left = resampled_.size() - resampled_head_;
    std::memmove(resampled_.data(), resampled_.data() + resampled_head_,
                 sizeof(float) * left);
    resampled_head_ = 0;
    resampled_.resize(left);
  }
}

void DuplexFrontEnd::to_dac(const float* pcm_44k, size_t n, std::vector<float>& pcm_48k) {
  pcm_48k.clear();
  up_.process(pcm_44k, n, pcm_48k);
}

}  // namespace fornace_voice
