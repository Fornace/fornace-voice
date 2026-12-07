// fornace_voice_showcase: renders a fixed set of expressive samples through the fv_* C
// ABI and writes <out_dir>/<id>.wav plus samples_manifest.json.
//
//   fornace_voice_showcase [OUT_DIR]   (default $HOME/works/artifacts/fornace-voice/samples)

#include "fornace_voice.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "common/util.h"

namespace {

struct Case {
  const char* id;
  const char* category;
  const char* desc;
  const char* task;
  const char* lang;
  const char* text;
  const char* voice_ref = nullptr;
  int use_prompt_latent = 0;
  int speaker_slot = FV_SPEAKER_DEFAULT;
  const char* ip = nullptr;
  const char* instruction = nullptr;
  const char* style = nullptr;
  const char* emotion = nullptr;
  uint64_t seed = 42;
  int flow_steps = 10;
};

constexpr float kSigma = 0.15f;
constexpr int kMaxDecodeSteps = 220;

const Case kCases[] = {
    {.id = "01_en_laugh_emma",
     .category = "English Inline [Laughter]",
     .desc = "Built-in US_Emma voice bursting into genuine mid-sentence laughter via [Laughter] tag",
     .task = "ip", .lang = "en",
     .text = "I told it to laugh right in the middle of a sentence [Laughter] and it actually did! That sounded completely natural.",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_Emma", .seed = 1895},
    {.id = "02_en_sigh_uhm_james",
     .category = "English [Sigh] + [Uhm] Hesitation",
     .desc = "Built-in US_James voice with audible sigh and natural mid-thought hesitation",
     .task = "ip", .lang = "en",
     .text = "[Sigh] I checked the server logs twice this morning, and [Uhm] the bug was hiding in a single line of code the whole time.",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_James"},
    {.id = "03_en_surprise_stella",
     .category = "English [Surprise-oh] + [Laughter] + [Question-huh]",
     .desc = "Built-in US_Stella voice combining surprise exclamation, laughter, and questioning inflection",
     .task = "ip", .lang = "en",
     .text = "[Surprise-oh] Wait, are you serious? We actually got it running natively on Metal in under a second? [Laughter] How is that even possible [Question-huh]",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_Stella", .seed = 77},
    {.id = "04_en_british_charlotte",
     .category = "British Narrative (UK_Charlotte)",
     .desc = "Built-in UK_Charlotte crisp British audiobook narration",
     .task = "ip", .lang = "en",
     .text = "The garden will remain open until sunset, provided the weather along the coast stays clear.",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "UK_Charlotte", .seed = 1895},
    {.id = "05_freeform_coach_en",
     .category = "Freeform Direction: Energetic Coach",
     .desc = "Zero-reference freeform instruction guiding punchy, energetic coaching tone",
     .task = "freeform", .lang = "en",
     .text = "Keep your eyes forward and your shoulders relaxed! One more round, stay sharp, you can do this!",
     .speaker_slot = FV_SPEAKER_ZERO,
     .instruction = "Sound like an encouraging sports coach, energetic and firm without shouting.",
     .seed = 1895},
    {.id = "06_freeform_storyteller_en",
     .category = "Freeform Direction: Intimate Late-Night Storyteller",
     .desc = "Zero-reference freeform instruction for warm, unhurried nostalgic narration with [Breathing]",
     .task = "freeform", .lang = "en",
     .text = "[Breathing] The old radio crackled softly as the storm moved across the valley.",
     .speaker_slot = FV_SPEAKER_ZERO,
     .instruction = "Speak in a warm, intimate storytelling voice, with a gentle pace and a hint of nostalgia."},
    {.id = "07_zh_laugh_clone",
     .category = "Chinese Cloned Voice + [Laughter] + [Question-ei]",
     .desc = "Zero-shot voice clone (lingguang) with spontaneous laughter and playful questioning tag",
     .task = "tts", .lang = "zh",
     .text = "[Laughter] 你居然真的把那封信藏在旧钟后面了？[Question-ei] 快老实交代，还藏了什么秘密？",
     .voice_ref = "lingguang", .use_prompt_latent = 1},
    {.id = "08_zh_sigh_cough",
     .category = "Chinese Cloned Voice + [Sigh] + [Cough]",
     .desc = "Zero-shot voice clone (lingguang) with inline sigh and cough paralinguistic events",
     .task = "tts", .lang = "zh",
     .text = "[Sigh] 雨还是没有停，[Cough] 我们恐怕只能把今晚的活动改到室内了。",
     .voice_ref = "lingguang", .use_prompt_latent = 1, .seed = 1895},
    {.id = "09_emotion_happy",
     .category = "Emotion Control: Happy (高兴)",
     .desc = "Same sentence synthesized with explicit Happy emotion conditioning",
     .task = "emotion", .lang = "zh",
     .text = "所有的测试都顺利通过了，我们终于可以把这个好消息告诉大家！",
     .voice_ref = "lingguang", .emotion = "高兴"},
    {.id = "10_emotion_sad",
     .category = "Emotion Control: Sad (悲伤)",
     .desc = "Same sentence synthesized with explicit Sad emotion conditioning",
     .task = "emotion", .lang = "zh",
     .text = "所有的测试都顺利通过了，我们终于可以把这个好消息告诉大家。",
     .voice_ref = "lingguang", .emotion = "悲伤"},
    {.id = "11_emotion_angry",
     .category = "Emotion Control: Angry (愤怒)",
     .desc = "Same sentence synthesized with explicit Angry emotion conditioning",
     .task = "emotion", .lang = "zh",
     .text = "所有的测试都顺利通过了，我们终于可以把这个好消息告诉大家！",
     .voice_ref = "lingguang", .emotion = "愤怒"},
    {.id = "12_ip_wukong_theatrical",
     .category = "Theatrical Persona: Wukong (悟空) + [Laughter]",
     .desc = "Built-in expressive character persona Wukong with theatrical laughter",
     .task = "ip", .lang = "zh",
     .text = "[Laughter] 俺老孙在八卦炉里炼了七七四十九天，这点小风小浪，能奈我何！",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "悟空"},
    {.id = "13_voice_design_empress",
     .category = "Voice Design: Dramatic Empress",
     .desc = "Voice synthesized from a dramatic character description without reference audio",
     .task = "voice_design", .lang = "zh",
     .text = "本宫赏你的，是恩典；本宫不给的，你断不能抢。在这后宫里，规矩重于天。",
     .speaker_slot = FV_SPEAKER_ZERO,
     .style = "这是一个宫斗剧中的威严皇后的声音，展现了充满张力的戏剧叙事风格。她使用雍容华贵的普通话，中年女性声音沉稳。语速雍容和缓，但每个字都掷地有声。"},
    {.id = "14_multilingual_spanish",
     .category = "Multilingual Spanish (Cloned Voice)",
     .desc = "Cross-lingual Spanish synthesis from Chinese reference voice (lingguang)",
     .task = "multilingual", .lang = "es",
     .text = "El jardín permanece abierto hasta el atardecer, y hoy vamos a preparar algo muy especial.",
     .voice_ref = "lingguang", .use_prompt_latent = 1},
    {.id = "15_italian_laugh_emma",
     .category = "Zero-Shot Italian + [Laughter] (US_Emma)",
     .desc = "Zero-shot Italian synthesis with Target language: Italian and inline [Laughter] on US_Emma",
     .task = "ip", .lang = "Italian",
     .text = "[Laughter] Ciao Francesco! Questa cosa è incredibile, funziona anche in italiano!",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_Emma"},
    {.id = "16_italian_sigh_laugh_clone",
     .category = "Zero-Shot Italian Cloned + [Sigh] + [Laughter]",
     .desc = "Zero-shot Italian synthesis on cloned voice (lingguang) with both [Sigh] and [Laughter] inline",
     .task = "tts", .lang = "Italian",
     .text = "[Sigh] Pensavo che non parlasse italiano, e invece [Laughter] parla benissimo!",
     .voice_ref = "lingguang", .use_prompt_latent = 1},
    {.id = "17_en_laugh_5step_fast",
     .category = "5-Step EPSS Low-NFE Fast Mode + [Laughter] (US_Emma)",
     .desc = "5-step EPSS low-NFE flow schedule (compiled Metal graph) on US_Emma with [Laughter]",
     .task = "ip", .lang = "en",
     .text = "I told it to laugh right in the middle of a sentence [Laughter] and it actually did! That sounded completely natural.",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_Emma", .flow_steps = 5},
    {.id = "18_it_laugh_5step_fast",
     .category = "5-Step EPSS Low-NFE Fast Mode Italian + [Laughter]",
     .desc = "5-step EPSS low-NFE flow schedule on Zero-Shot Italian with [Laughter]",
     .task = "ip", .lang = "Italian",
     .text = "[Laughter] Ciao Francesco! Questa cosa è incredibile, funziona anche in italiano!",
     .speaker_slot = FV_SPEAKER_ZERO, .ip = "US_Emma", .flow_steps = 5},
};

std::string quoted(const char* s) { return "\"" + fornace_voice::json_escape(s ? s : "") + "\""; }

}  // namespace

int main(int argc, char** argv) {
  const std::string out_dir =
      (argc > 1) ? argv[1] : fornace_voice::home_path("works/artifacts/fornace-voice/samples");
  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) {
    std::fprintf(stderr, "Cannot create %s: %s\n", out_dir.c_str(), ec.message().c_str());
    return 1;
  }

  fv_config_t cfg = fv_config_default();
  char err[512] = {0};
  fv_engine_t* eng = fv_engine_create(&cfg, err, sizeof(err));
  if (!eng) {
    std::fprintf(stderr, "Engine init failed: %s\n", err);
    return 1;
  }

  // Warmup pass: compiles the Metal graphs before the timed cases.
  {
    fv_request_t w = fv_request_default();
    w.task = "ip"; w.ip_voice = "US_Emma"; w.language_id = "en";
    w.text = "Warmup."; w.max_decode_steps = 6;
    fv_result_t wr{};
    if (fv_synthesize(eng, &w, &wr, err, sizeof(err))) fv_free_pcm(wr.pcm);
  }

  std::ofstream jf(out_dir + "/samples_manifest.json");
  jf << "[\n";
  const size_t n_cases = sizeof(kCases) / sizeof(kCases[0]);
  double sum_rtf = 0.0;
  for (size_t i = 0; i < n_cases; ++i) {
    const Case& c = kCases[i];
    fv_request_t req = fv_request_default();
    req.task = c.task;
    req.text = c.text;
    req.language_id = c.lang;
    req.voice_ref = c.voice_ref;
    req.use_prompt_latent = c.use_prompt_latent;
    req.speaker_slot = c.speaker_slot;
    req.ip_voice = c.ip;
    req.instruction = c.instruction;
    req.style = c.style;
    req.emotion = c.emotion;
    req.sigma = kSigma;
    req.seed = c.seed;
    req.flow_steps = c.flow_steps;
    req.max_decode_steps = kMaxDecodeSteps;

    fv_result_t res{};
    if (!fv_synthesize(eng, &req, &res, err, sizeof(err))) {
      std::fprintf(stderr, "Case %s failed: %s\n", c.id, err);
      fv_engine_destroy(eng);
      return 1;
    }
    const std::string wav = std::string(c.id) + ".wav";
    const bool saved = fv_save_wav((out_dir + "/" + wav).c_str(), res.pcm, res.num_samples,
                                    res.sample_rate) != 0;
    fv_free_pcm(res.pcm);
    if (!saved) {
      std::fprintf(stderr, "Case %s: cannot write %s/%s\n", c.id, out_dir.c_str(), wav.c_str());
      fv_engine_destroy(eng);
      return 1;
    }
    sum_rtf += res.rtf;

    std::printf("[%02zu/%02zu] %-28s | steps=%3d | dur=%5.2fs | prefill=%5.1fms | ar+flow=%6.1fms | vae=%5.1fms | total=%6.1fms | RTF=%.3f\n",
                i + 1, n_cases, c.id, res.latent_steps, res.duration_s,
                res.prefill_ms, res.ar_flow_ms, res.vae_decode_ms, res.total_ms, res.rtf);

    jf << "  {\n"
       << "    \"id\": " << quoted(c.id) << ",\n"
       << "    \"category\": " << quoted(c.category) << ",\n"
       << "    \"desc\": " << quoted(c.desc) << ",\n"
       << "    \"task\": " << quoted(c.task) << ",\n"
       << "    \"lang\": " << quoted(c.lang) << ",\n"
       << "    \"text\": " << quoted(c.text) << ",\n"
       << "    \"wav\": " << quoted(wav.c_str()) << ",\n"
       << "    \"latent_steps\": " << res.latent_steps << ",\n"
       << "    \"duration_s\": " << res.duration_s << ",\n"
       << "    \"prefill_ms\": " << res.prefill_ms << ",\n"
       << "    \"ar_flow_ms\": " << res.ar_flow_ms << ",\n"
       << "    \"vae_decode_ms\": " << res.vae_decode_ms << ",\n"
       << "    \"total_ms\": " << res.total_ms << ",\n"
       << "    \"rtf\": " << res.rtf << "\n"
       << "  }" << (i + 1 < n_cases ? ",\n" : "\n");
  }
  jf << "]\n";
  std::printf("=== Completed %zu expressive samples | Mean RTF = %.3f ===\n", n_cases, sum_rtf / n_cases);
  fv_engine_destroy(eng);
  return 0;
}
