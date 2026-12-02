'''
Find audio with ultrasonic energy

Purpose: 
The goal of this program is to take a continuous recordings (e.g., a 30 min recording from an AudioMoth 
that recorded all night) and separate out the pieces that have energy above a threshold into individual
audio files with approx energy level in the filename

How to run from root (audio-signal-analysis):
Basic run
  python programs/bats_2026_11/find_audio_with_ultrasonic_energy.py --filename '20260912_231500_subsection' --input_directory './data/audio' --output_directory './data/audio' --sr 192000
  
  
  

Additional arguments:
  --cutoff_hz 17000 # raise if you want higher frequency bats only
  --min_num_of_calls_per_pass 2 # Raise to 3 if you want to cut out lower quality potential bat passes
  --time_between_passes_ms 3000 # raise from 3 to 5 seconds if you want to lump bat passes close together in time into the same file
  --padding_ms 1000 # raise to more than 1 second if you want more audio to be included before and after detected sounds

  '''

import librosa
from vad import EnergyVAD # https://pypi.org/project/energy-vad/
import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf
import argparse


# normalize audio signal so volume is consistent across files
def rms_normalize(y: np.ndarray, target_dBFS:float = -30.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y**2))
    current_dBFS = 20 * np.log10(rms + 1e-9)
    gain = 10 ** ((target_dBFS - current_dBFS) / 20)
    return y * gain


def get_voice_activity_timestamps(*, vad_output: np.ndarray, frame_shift: int, min_silence_duration: int = 1000):
    min_silence_frames = int(min_silence_duration / frame_shift)

    groups = []
    start_idx = None
    silence_counter = 0

    for i, frame in enumerate(vad_output):
        if frame == 1:
            if start_idx is None:
                start_idx = i
            silence_counter = 0
        else:
            if start_idx is not None:
                silence_counter += 1
                if silence_counter >= min_silence_frames:
                    # Silence is long enough, so close the current voice group
                    end_idx = i - silence_counter
                    start_time = start_idx * frame_shift / 1000
                    end_time = (end_idx + 1) * frame_shift / 1000
                    groups.append({
                        'start': round(start_time, 4),
                        'end': round(end_time, 4)
                    })
                    start_idx = None
                    silence_counter = 0

    # Handle case where audio ends with voice activity
    if start_idx is not None:
        end_time = (len(vad_output)+1) * frame_shift / 1000
        groups.append({
            'start': round(start_idx * frame_shift / 1000, 4),
            'end': round(end_time, 4)
        })

    return groups

# Function to spit an audio into an array of individual audios by timestamp.
# Assumes timestamps are in format {'start': time in seconds, 'end': time in seconds}
def split_audio_by_timestamps(audio: np.ndarray, timestamps, sr = 16000) -> list[np.ndarray]:
    audio_array: list[np.ndarray] = []
    for i, ts in enumerate(timestamps):
        start_sample = int(float(ts['start']) * sr) # convert start time into sample index
        end_sample = int(float(ts['end']) * sr)
        segment = audio[start_sample:end_sample] # Extract the segment using start and ending sample index
        audio_array.append(segment) # append segment into the array
    return audio_array

if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--filename', type=str, default=None)
  parser.add_argument('--input_directory', type=str, default=None)
  parser.add_argument('--output_directory', type=str, default=None)
  parser.add_argument('--sr', type=int)
  parser.add_argument('--cutoff_hz', type=int, default=17000)
  parser.add_argument('--min_num_of_calls_per_pass', type=int, default=0.5)
  parser.add_argument('--time_between_passes_ms', type=int, default=3000)
  parser.add_argument('--padding_ms', type=int, default=1000)
  args = parser.parse_args()
  filename = args.filename
  input_directory = args.input_directory
  output_directory = args.output_directory
  SR = args.sr
  CUTOFF_HZ = args.cutoff_hz
  MIN_NUM_OF_CALLS_PER_PASS = args.min_num_of_calls_per_pass
  TIME_BETWEEN_PASSES = args.time_between_passes_ms
  PADDING_MS = args.padding_ms

  print('loading audio')
  filepath = f'{input_directory}/{filename}.wav'

  file, _ = librosa.load(filepath, sr=SR)
  ORDER = 4 # higher numbers means steeper cutoffs with more potential artifacts

  print('applying filter')
  # Butterworth high-pass filter
  sos = butter(
      N=ORDER,
      Wn=CUTOFF_HZ,
      btype='highpass',
      fs=sr,
      output='sos'
  )

  # Apply zero-phase filtering
  file_filtered = sosfiltfilt(sos, file)

  print('normalizing audio')
  # Normalize audio signal so amplitude/volume is consistent across files using root mean square energy
  file_normalized = rms_normalize(file_filtered, target_dBFS=-30.0)

  print('performing vad')
  FRAME_LENGTH = 5 # milliseconds
  FRAME_SHIFT = 2 # milliseconds

  # VAD
  vad = EnergyVAD(
      frame_length=FRAME_LENGTH,
      frame_shift=FRAME_SHIFT,
      sample_rate=SR,
      energy_threshold=ENERGY_THRESHOLD)
  vad_output = vad(file_normalized)

  print('retrieving timestamps')
  # Get timestamps for bat passes
  passes = get_voice_activity_timestamps(vad_output=vad_output, frame_shift=FRAME_SHIFT, min_silence_duration=TIME_BETWEEN_PASSES)

  # Add padding around bat passes
  passes2 = []
  for call in passes:
    start2 = call['start'] - PADDING_MS / 1000
    end2 = call['end'] + PADDING_MS / 1000
    passes2.append({'start': start2, 'end': end2})

  print('Identified ', len(passes2), ' potential bat passes with energy above ', CUTOFF_HZ, 'Hz :\n', passes2)

  print('saving audios')
  call_audios = split_audio_by_timestamps(file, passes2, sr)

  for i, audio in enumerate(call_audios):
    call_filename = f'{filename}_{i}_{passes2[i]['start']}s.wav'
    sf.write(f'{output_directory}/{call_filename}', audio, SR)