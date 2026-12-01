from __future__ import absolute_import, division, print_function, unicode_literals
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "model"))   # MP-SENet code (env, dataset, models/)
import glob
import os
import argparse
import json
from re import S
import torch
import soundfile as _sf
from env import AttrDict
from dataset import mag_pha_stft, mag_pha_istft
from models.model import MPNet
import soundfile as sf
from rich.progress import track

h = None
device = None

def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict

def scan_checkpoint(cp_dir, prefix):
    pattern = os.path.join(cp_dir, prefix + '*')
    cp_list = glob.glob(pattern)
    if len(cp_list) == 0:
        return ''
    return sorted(cp_list)[-1]

def inference(a):
    model = MPNet(h).to(device)

    state_dict = load_checkpoint(a.checkpoint_file, device)
    model.load_state_dict(state_dict['generator'])

    test_indexes = sorted(f for f in os.listdir(a.input_noisy_wavs_dir) if f.lower().endswith(".wav"))
    if not test_indexes:
        sys.exit("no .wav files in " + a.input_noisy_wavs_dir)

    os.makedirs(a.output_dir, exist_ok=True)

    model.eval()

    with torch.no_grad():
        for index in track(test_indexes):
            noisy_wav, sr = _sf.read(os.path.join(a.input_noisy_wavs_dir, index), dtype="float32")
            if sr != h.sampling_rate or noisy_wav.ndim != 1:
                raise ValueError(f"{index}: expected {h.sampling_rate} Hz mono, got {sr} Hz, shape {noisy_wav.shape}")
            noisy_wav = torch.FloatTensor(noisy_wav).to(device)
            norm_factor = torch.sqrt(len(noisy_wav) / torch.sum(noisy_wav ** 2.0)).to(device)
            noisy_wav = (noisy_wav * norm_factor).unsqueeze(0)
            noisy_amp, noisy_pha, noisy_com = mag_pha_stft(noisy_wav, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            amp_g, pha_g, com_g = model(noisy_amp, noisy_pha)
            audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            audio_g = audio_g / norm_factor

            output_file = os.path.join(a.output_dir, index)

            sf.write(output_file, audio_g.squeeze().cpu().numpy(), h.sampling_rate, 'PCM_16')


def main():
    print('Initializing Inference Process..')

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '--input_noisy_wavs_dir', dest='input_noisy_wavs_dir', default='input',
                        help='folder of noisy 16 kHz mono WAVs')
    parser.add_argument('--output', '--output_dir', dest='output_dir', default='output',
                        help='enhanced WAVs are written here with the same file names')
    parser.add_argument('--checkpoint_file', default=str(REPO / 'weights' / 'B_shaped' / 'g_best'),
                        help='generator weights; config.json must be next to it')
    a = parser.parse_args()

    config_file = os.path.join(os.path.split(a.checkpoint_file)[0], 'config.json')
    with open(config_file) as f:
        data = f.read()

    global h
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    global device
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    inference(a)


if __name__ == '__main__':
    main()
