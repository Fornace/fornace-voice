// fornace_voice_reproject: rebuild a candidate's voice cache through its own heads.
//
// A cached voice holds two frozen inputs (raw CAMPPlus spk_emb [1,192] and the
// AudioVAE prompt_latent [1,T,64]) and two head-dependent rows: spk_proj =
// spk_head(spk_emb) and prompt_hidden = linear_proj_audio(prompt_latent). When
// fine-tuning trains spk_head / linear_proj_audio, the base cache's projected
// rows no longer match the candidate. This tool keeps the frozen inputs
// byte-identical and recomputes the projected rows with the candidate weights,
// exactly as fornace_voice_encode does.
//
//   fornace_voice_reproject --base-voices DIR --model-dir CANDIDATE --out DIR
//
// Writes voices_cache.safetensors (same keys and shapes) plus a copied
// voices_manifest.json and a reproject.json receipt.

#include <mlx/mlx.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>

#include "common/dims.h"
#include "model/aggregator.h"
#include "model/lm_trunk.h"
#include "model/weights.h"

namespace mx = mlx::core;
namespace fs = std::filesystem;

[[noreturn]] static void die(const std::string& m) {
  std::fprintf(stderr, "fornace_voice_reproject: %s\n", m.c_str());
  std::exit(1);
}

int main(int argc, char** argv) {
  std::string base, model, out;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--base-voices") base = need();
    else if (a == "--model-dir") model = need();
    else if (a == "--out") out = need();
    else die("unknown argument " + a);
  }
  if (base.empty() || model.empty() || out.empty()) {
    die("usage: --base-voices DIR --model-dir CANDIDATE --out DIR");
  }
  if (fs::exists(out)) die("--out already exists: " + out);

  try {
    const fornace_voice::WeightMap weights = fornace_voice::load_model_weights(model);
    fornace_voice::SpeakerHead spk;
    spk.load(weights, mx::float32);
    fornace_voice::LatentAggregator aggregator;
    aggregator.load(weights, mx::float32);

    auto cache = mx::load_safetensors(base + "/voices_cache.safetensors").first;
    std::unordered_map<std::string, mx::array> outt;
    int voices = 0;
    for (const auto& [key, t] : cache) {
      const std::string suffix = ".spk_emb";
      if (key.size() <= suffix.size() || key.compare(key.size() - suffix.size(), suffix.size(), suffix)) continue;
      const std::string name = key.substr(0, key.size() - suffix.size());
      auto lat_it = cache.find(name + ".prompt_latent");
      auto hid_it = cache.find(name + ".prompt_hidden");
      if (lat_it == cache.end() || hid_it == cache.end() || !cache.count(name + ".spk_proj")) {
        die("voice " + name + " lacks a cached tensor");
      }
      if (t.shape() != mx::Shape{1, fornace_voice::kSpeakerDim}) die(name + ".spk_emb must be [1,192]");
      mx::array proj = spk.project(t);

      mx::array lat = mx::astype(lat_it->second, mx::float32);
      const int rows = static_cast<int>(lat.size() / fornace_voice::kLatentDim);
      mx::array hid =
          mx::reshape(aggregator.aggregate(mx::reshape(lat, {rows, 1, fornace_voice::kLatentDim})),
                      {1, rows, fornace_voice::kLmHidden});
      if (hid.shape() != hid_it->second.shape()) die(name + ": prompt_hidden shape changed");

      // Frozen inputs keep their exact stored bytes and dtype.
      outt.emplace(name + ".spk_emb", t);
      outt.emplace(name + ".prompt_latent", lat_it->second);
      outt.emplace(name + ".spk_proj", mx::astype(proj, cache.at(name + ".spk_proj").dtype()));
      outt.emplace(name + ".prompt_hidden", mx::astype(hid, hid_it->second.dtype()));
      ++voices;
    }
    if (voices == 0) die("no voices in base cache");
    for (auto& kv : outt) mx::eval(kv.second);

    fs::create_directories(out);
    mx::save_safetensors(out + "/voices_cache.safetensors", outt);
    fs::copy_file(base + "/voices_manifest.json", out + "/voices_manifest.json");
    std::ofstream r(out + "/reproject.json");
    r << "{\"base_voices\": \"" << fs::absolute(base).string() << "\", \"model_dir\": \""
      << fs::absolute(model).string() << "\", \"voices\": " << voices
      << ", \"recomputed\": [\"spk_proj\", \"prompt_hidden\"], \"copied\": [\"spk_emb\", \"prompt_latent\"]}\n";
    std::printf("reprojected %d voices into %s\n", voices, out.c_str());
  } catch (const std::exception& e) {
    die(e.what());
  }
  return 0;
}
