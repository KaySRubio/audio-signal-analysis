'''
Find audio with ultrasonic energy

Purpose: 
The goal of this program is to take a continuous recordings (e.g., a 30 min recording from an AudioMoth 
that recorded all night) and separate out the pieces that have energy above a threshold into individual
audio files with approx energy level in the filename
The threshold is defined as taking the energy level of the quietest 25% of frames and multiplying by 3, and
anything louder than that is included as a potential bat pass IF it has at least 2 calls. The 2-call requirement
helps filter out single splash sounds.
Except for the occasional single-bat-call, it has extremely low false negatives. It does have false positives
especially with bird calls, repeat splash sounds, etc. But as a first pass, it massively reduces the amount of audio
to parse through. For most files, cuts out 95% of audio. 
For 30-min audio, takes 3-4 min per file. Restarting computer periodically and having fewer programs running helps

How to run from root (audio-signal-analysis):
Basic run on 1 file (specify filename)
  python projects/2026_11_bats/find_audio_with_ultrasonic_energy3.py --filename '20260912_231500_subsection' --input_directory './data/audio' --output_directory './data/audio' --sr 192000

To run the program repeatedly from the command line on each file in a directory(avoiding memory issues)
-- check if using .WAV or .wav and fix below
  for f in ./data/audio/20261014_Melrose_Audiomoth/*.WAV; do python programs/bats_2026_11/find_audio_with_ultrasonic_energy3.py --filename "$(basename "$f" .WAV)" --input_directory './data/audio/20261014_Melrose_Audiomoth' --output_directory './data/audio/20261014_split' --sr 192000
  done
  
Basic run on all files in a directory (don't use filename arg)
  python programs/2026_11_bats/find_audio_with_ultrasonic_energy3.py --input_directory './data/audio/20260912_Melrose_Audiomoth_todo' --output_directory './data/audio/20260912_Melrose_Audiomoth_split_by_bat_pass' --sr 192000
--> This one slows down with each file, need to fix memory leaks below?

--> if it doesn't run at all, check the file extensions .WAV or .wav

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
import time
from pathlib import Path
from typing import Any, Literal
from collections.abc import Callable
from typing import TypedDict
import gc

class Timestamp(TypedDict):
    start: float
    end: float

def get_voice_activity_timestamps_with_min_calls(
    *,
    vad_output: np.ndarray,
    frame_shift: int,
    min_silence_duration: int = 1000,
    min_number_of_calls: int = 1
) -> list[Timestamp]:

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
                    end_idx = i - silence_counter

                    # Extract the VAD segment for this group
                    group = vad_output[start_idx:end_idx + 1]

                    # Count distinct bursts (0-to-1 transitions)
                    num_bursts = np.sum(
                        (group[1:] == 1) & (group[:-1] == 0)
                    ) + (group[0] == 1)

                    if num_bursts >= min_number_of_calls:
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
        end_idx = len(vad_output) - 1
        group = vad_output[start_idx:end_idx + 1]

        num_bursts = np.sum(
            (group[1:] == 1) & (group[:-1] == 0)
        ) + (group[0] == 1)

        if num_bursts >= min_number_of_calls:
            groups.append({
                'start': round(start_idx * frame_shift / 1000, 4),
                'end': round((end_idx + 1) * frame_shift / 1000, 4)
            })

    return groups

def find_all_files_and_apply_function(
    path_to_directory: Path | str,
    file_extension: Literal[".xlsx", ".txt", ".csv", ".wav", ".WAV"],
    callback_func: Callable[[str], Any],
):
    path_to_directory = Path(
        path_to_directory
    )  # turn to a path in case user passed a string

    files = sorted(path_to_directory.rglob("*" + file_extension))
    num_of_files = len(files)
    if num_of_files == 0:
       print("No files of extension ", file_extension, " in folder")

    for i, file in enumerate(files):
        try:
            print(f"Processing {file.name}, {i+1} of {num_of_files}")
            callback_func(file.stem)

        except Exception as e:
            print("Error with file ", file.name, ":", e)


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

def find_bat_passes(filename):

  print('loading audio: ', filename)
  filepath = f'{input_directory}/{filename}.wav'

  audio, _ = librosa.load(filepath, sr=SR)
  ORDER = 4 # higher numbers means steeper cutoffs with more potential artifacts

  print('applying filter')
  # Butterworth high-pass filter
  sos = butter(
      N=ORDER,
      Wn=CUTOFF_HZ,
      btype='highpass',
      fs=SR,
      output='sos'
  )

  # Apply zero-phase filtering
  audio_filtered = sosfiltfilt(sos, audio)

  print('using vad to find the best energy threshold')
  FRAME_LENGTH = 5 # milliseconds
  FRAME_SHIFT = 2 # milliseconds

  # VAD
  vad = EnergyVAD(
      frame_length=FRAME_LENGTH,
      frame_shift=FRAME_SHIFT,
      sample_rate=SR,
  )
  energy_output = vad.compute_energy(audio_filtered)

  # calculate the frames that are 3x louder than the quietest 25% of frames
  RATIO = 3
  ENERGY_THRESHOLD = np.percentile(energy_output, 25) * RATIO
  print('energy threshold selected: ', ENERGY_THRESHOLD)

  print('performing VAD to find potential bat passes')
  # VAD
  vad = EnergyVAD(
      frame_length=FRAME_LENGTH,
      frame_shift=FRAME_SHIFT,
      sample_rate=SR,
      energy_threshold=ENERGY_THRESHOLD
  )
  vad_output = vad(audio_filtered)

  percent_of_file_kept = round(sum(vad_output) / len(vad_output) * 100, 2)
  print('Retained ', percent_of_file_kept, '% of original audio')

  print('retrieving timestamps')
  
  # Get timestamps for calls
  passes = get_voice_activity_timestamps_with_min_calls(vad_output=vad_output, frame_shift=FRAME_SHIFT, min_silence_duration=TIME_BETWEEN_PASSES, min_number_of_calls=2)

  file_duration_s = len(audio) / SR

  passes2 = []
  for call in passes:
    start2 = call['start'] - 1
    start2 = max(start2, 0)
    end2 = call['end'] + 1
    min(end2, file_duration_s)
    passes2.append({'start': start2, 'end': end2})

  call_audios = split_audio_by_timestamps(audio, passes2, SR)

  print('Identified ', len(passes2), ' potential bat passes with energy above ', CUTOFF_HZ, 'Hz :\n', passes2)

  print('saving audios')
  call_audios = split_audio_by_timestamps(audio, passes2, SR)

  for i, individual_audio in enumerate(call_audios):
    start_time_minutes = round(passes2[i]['start'] / 60, 2)
    call_filename = f'{filename}_{i}_{start_time_minutes}m.wav'
    sf.write(f'{output_directory}/{call_filename}', individual_audio, SR)

  end = time.perf_counter()

  # Try to resolve memory issues
  del audio
  del audio_filtered
  del call_audios
  num_deleted = gc.collect()
  print('deleted: ', num_deleted)
  print(f"Elapsed time: {(end - start)/60:.2f} minutes")

if __name__ == '__main__':

  start = time.perf_counter()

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

  if filename == None:
    find_all_files_and_apply_function(
      input_directory,
      ".WAV",
      find_bat_passes,
  )
  else:
    find_bat_passes(filename)




