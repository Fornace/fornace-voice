# coding=utf-8
# Fornace Voice configuration (see LICENSE for third-party attribution).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import logging

from transformers import PretrainedConfig
from audio_tokenizer.configuration_audio_vae import AudioVAEconfig

logger = logging.getLogger(__name__)

_ATTN_KEYS = ("_attn_implementation", "attn_implementation")


def _relax_flash_attn_pins(config, _relaxed=None):
    """Translate released FlashAttention pins to the installed SDPA contract.

    Fornace Voice's FlashAttention window is an inclusive left distance: window=64
    retains the current key and 64 predecessors. the LM trunk's SDPA mask instead
    excludes keys <= query - sliding_window, so it needs a width of 65.
    Translate only while changing a FlashAttention pin, never a second time.
    """
    if importlib.util.find_spec("flash_attn") is not None:
        return config

    relaxed = [] if _relaxed is None else _relaxed
    if isinstance(config, dict):
        converting = any(config.get(key) == "flash_attention_2" for key in _ATTN_KEYS)
        if converting and config.get("use_sliding_window"):
            window = config.get("sliding_window")
            if window is not None:
                if type(window) is not int or window < 0:
                    raise ValueError("FlashAttention sliding_window must be a nonnegative integer")
                config["sliding_window"] = window + 1
        for key, value in config.items():
            if key in _ATTN_KEYS and value == "flash_attention_2":
                config[key] = "sdpa"
                relaxed.append(key)
            else:
                _relax_flash_attn_pins(value, relaxed)
    elif isinstance(config, (list, tuple)):
        for item in config:
            _relax_flash_attn_pins(item, relaxed)

    if _relaxed is None and relaxed:
        logger.warning(
            "flash-attn is not installed; %d attention pin(s) in this "
            "checkpoint were switched to SDPA, translating active inclusive "
            "FlashAttention windows to SDPA widths. Numerical parity is not "
            "established by this backend selection.",
            len(relaxed),
        )
    return config


class FornaceVoiceConfig(PretrainedConfig):
    model_type = "dense"  # on-disk config.json preserves its own model_type via to_dict()

    def __init__(
        self,
        llm_config: dict = None,
        audio_tokenizer_config: AudioVAEconfig = None,
        ditar_config: dict = None,
        aggregator_config: dict = None,
        model_type: str = None,
        **kwargs
    ):
        _relax_flash_attn_pins(llm_config)
        _relax_flash_attn_pins(audio_tokenizer_config)
        self.model_type = model_type
        self.llm_config = llm_config
        self.audio_tokenizer_config = AudioVAEconfig(**audio_tokenizer_config) if isinstance(audio_tokenizer_config, dict) else audio_tokenizer_config
        self.ditar_config = ditar_config
        self.aggregator_config = aggregator_config
        super().__init__(**kwargs)

    def to_dict(self):
        """Serialise, keeping ``model_type`` as the checkpoint's own value.

        ``PretrainedConfig.to_dict`` replaces ``model_type`` with the class
        attribute, so a dense checkpoint saved through ``save_pretrained``
        would come back as the class default and be rebuilt on the MoE code
        path: a different LLM class against dense weights.
        """
        output = super().to_dict()
        if self.model_type:
            output["model_type"] = self.model_type
        return output
