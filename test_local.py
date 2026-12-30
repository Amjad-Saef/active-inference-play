"""Small CPU integration tests. No downloads or pre-trained weights."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from pilot import main, parse_args, timing, REVISIONS


class LocalPilotTests(unittest.TestCase):
    def test_defaults(self):
        for benchmark, size, turns in [(True, '0.5B', 10), (False, '1.5B', 32)]:
            flags = ['--benchmark'] if benchmark else []
            args = parse_args(['gain', '--device', 'cpu', *flags])
            self.assertEqual((args.size, args.turns), (size, turns))
            self.assertEqual((args.base, args.env), REVISIONS[size])

    def test_unavailable_xpu_fails_before_download(self):
        with patch('torch.xpu.is_available', return_value=False), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(['gain', '--device', 'xpu'])

    def test_timing(self):
        self.assertNotIn('seconds_per_turn', timing([11, 12], 10))
        summary = timing([11, 12, 3, 6], 4)
        self.assertEqual(summary['seconds_per_turn'], 4.5)
        self.assertEqual(summary['hours_for_6400'], 8)
        self.assertEqual(summary['timed_turns'], 2)

    def test_updates_and_frozen_control(self):
        # Exercise generation, scoring, gradients and files on real Qwen2 modules.
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
            dest = Path('tiny')
            vocab = {v: i for i, v in enumerate(['<pad>', '<eos>', '?', 'A', 'B', ':', 'hello', 'world'])}
            raw = Tokenizer(models.WordLevel(vocab, unk_token='?'))
            raw.pre_tokenizer = pre_tokenizers.Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token='<eos>',
                                          unk_token='?', pad_token='<pad>')
            tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}B:"
            tok.save_pretrained(dest)
            torch.manual_seed(29)
            cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                              intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
                              eos_token_id=1, pad_token_id=0, bos_token_id=1)
            Qwen2ForCausalLM(cfg).save_pretrained(dest)
            for frozen in (False, True):
                with patch('pilot.snapshot_download', return_value=str(dest)), contextlib.redirect_stdout(io.StringIO()):
                    args = ['gain', '--benchmark', '--device', 'cpu', '--turns', '3']
                    out = main(args + (['--frozen'] if frozen else []))
                trace = [json.loads(line) for line in (out / 'trace.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertEqual(len(trace), 3)
                for row in trace:
                    self.assertEqual(row['index'], row['gain'].index(max(row['gain'])))
                    self.assertIsNone(row['peak'])
                last = torch.load(out / 'latest.pt', weights_only=True)
                self.assertEqual(bool(last['mu'].count_nonzero()), not frozen)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual(summary['timed_turns'], 1)
                self.assertEqual(summary['turns_with_weight_change'], 0 if frozen else 3)
                self.assertEqual(summary['turns_with_two_distinct_messages'],
                                 sum(len(set(row['actions']) - {''}) >= 2 for row in trace))
                if summary['peak_process_gib'] is not None:
                    self.assertGreater(summary['peak_process_gib'], 0)
