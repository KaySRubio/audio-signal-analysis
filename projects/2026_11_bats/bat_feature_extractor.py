'''
Bat Feature Extractor (assumes 1 bat pass per file)
Created 27-Nov-2026
Last modified

To run:
python -m programs.bats_2026_11.bat_feature_extractor --filename '20260905_231505_bp1' --filepath './data/audio' --sr 192000

--> need to keep working on this to refine output further

'''

# TODO - this program assumes only 1 bat pass per file, but need to cut out long periods of silence with no bat passes

import librosa
import librosa.display
from vad import EnergyVAD # https://pypi.org/project/energy-vad/
from typing import List
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import zscore
import os
import sys
from pathlib import Path
from scipy.signal import butter, sosfiltfilt
import argparse


from utils.time_domain_utils import (
  rms_normalize,
  get_voice_activity_timestamps,
  get_timestamps_silences,
)
from utils.frequency_domain_utils import (
  extract_min_max_and_most_energy_frequencies
)

# VAD Settings --> adjust these depending on how fast the bat is making sounds
FRAME_LENGTH = 5 # milliseconds
FRAME_SHIFT = 2 # milliseconds
# Generally a silence longer than 90ms is should separate one search call from another
MIN_ICI = 20 # in milliseconds

# Apply High Pass Filter
# High pass filter cutoff to zero out frequencies below bat sounds --> adjust after checking spectrogram
CUTOFF = 17000 # Hz
ORDER = 4 # higher numbers means steeper cutoffs with more potential artifacts

# re-adjust energy threshold as needed to make sure waveform below makes sense
ENERGY_THRESHOLD = 1



FRAME_LENGTH_SPEC = 2048
HOP_LENGTH_SPEC = FRAME_LENGTH_SPEC//4

if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--filename', type=str, default=None)
  parser.add_argument('--filepath', type=str, default=None)
  parser.add_argument('--sr', type=int, default=192000)
  args = parser.parse_args()
  filename = args.filename
  filepath = args.filepath
  sr = args.sr

  try:
    print("Loading ", filename)
    file, _ = librosa.load(f"{filepath}/{filename}.wav", sr=sr)

    print("Applying Butterworth high-pass filter")
    # Butterworth high-pass filter
    sos = butter(
        N=ORDER,
        Wn=CUTOFF,
        btype='highpass',
        fs=sr,
        output='sos'
    )

    # Apply zero-phase filtering
    file_filtered = sosfiltfilt(sos, file)

    print("Normalizing audio signal")
    # Normalize audio signal so amplitude/volume is consistent across files using root mean square energy
    file_normalized = rms_normalize(file_filtered, target_dBFS=-30.0)
    
    # VAD
    vad = EnergyVAD(
      frame_length=FRAME_LENGTH,
      frame_shift=FRAME_SHIFT,
      sample_rate=sr,
      energy_threshold=ENERGY_THRESHOLD
    )

    print("Using VAD on file")
    vad_output = vad(file_normalized)
    
    # Get timestamps for calls
    calls = get_voice_activity_timestamps(vad_output=vad_output, frame_shift=FRAME_SHIFT, min_silence_duration=MIN_ICI)


    # Get timestamps for silences between calls
    icis = get_timestamps_silences(vad_output=vad_output, frame_shift=FRAME_SHIFT, min_silence_duration=MIN_ICI)
    # If the first ICI starts at 0, cut it off since we don't want that at the beginning
    if len(icis) > 0 and icis[0]['start'] == 0:
        icis = icis[1:]
    

    # If there are more calls than ICI's, cut the last call out
    if len(calls) > len(icis):
        calls = calls[:-1]

    # Extract time data
    starts = []
    ends = []
    durations_ms = []
    
    for call in calls:
        starts.append(call['start'])
        ends.append(call['end'])
        durations_ms.append((call['end'] - call['start']) * 1000)
    start_end_data = {'start': starts, 'end': ends, 'duration_ms': durations_ms}
    df = pd.DataFrame(start_end_data)
    # Add time_to_next_call_ms to the dataframe
    time_to_next_call_ms = []
    for ici in icis:
        time_to_next_call_ms.append((ici['end'] - ici['start']) * 1000)
    df['time_to_next_call_ms'] = time_to_next_call_ms
    average_call_duration = int(df["duration_ms"].mean())

    # todo - cut out ICIs that are longer than a certain time period and indicate new call?
    print(f'Identified {len(calls)} potential bat call(s) and {len(icis)} silences')
    print('average call duration is ', average_call_duration, 'ms')
    
    if(len(calls) < 3):
           print('consider lowering energy threshold has the program is not identifying many calls')
    if(average_call_duration > 30):
       print("consider raising enery threshold as the avg call duration is higher than expected for bats")


    # Convert back to frequency domain for later use
    stft_normalized = librosa.stft(
        file_normalized,
        n_fft=FRAME_LENGTH_SPEC,
        hop_length=HOP_LENGTH_SPEC
    )

    stft_normalized_abs = np.abs(stft_normalized) ** 2

    frequencies = librosa.fft_frequencies(
      sr=sr,
      n_fft=FRAME_LENGTH_SPEC
    )

    # Frequency domain data
    times = librosa.frames_to_time(
        np.arange(stft_normalized_abs.shape[1]),
        sr=sr,
        hop_length=HOP_LENGTH_SPEC
    )

    frequency_data = []
    for call in calls:
        energy_cutoff = 0.04
        call_data = extract_min_max_and_most_energy_frequencies(
            stft_normalized_abs,
            times,
            call['start'],
            call['end'],
            energy_cutoff,
            frequencies)
        frequency_data.append(call_data)
    # Add these as columns to the data frame
    min_freqs = []
    max_freqs = []
    max_energy_freqs = []
    for row in frequency_data:
        min_freqs.append(row['min_freq'])
        max_freqs.append(row['max_freq'])
        max_energy_freqs.append(row['max_energy_freq'])
    df['min_freq'] = min_freqs
    df['max_freq'] = max_freqs  
    df['max_energy_freq'] = max_energy_freqs
    # Calculate simple slopes for all calls and add to table
    df['slope'] = (df['min_freq'] - df['max_freq']) / ((df['end'] - df['start']) * 1000)

    # drop outliers
    # Look at duration outliers, first create a copy of the original data frame (to preserve original indexing)
    df_zscores = df.copy()
    df_zscores.drop(['duration_ms', 'time_to_next_call_ms', 'min_freq', 'max_freq', 'max_energy_freq', 'slope'], axis=1, inplace=True)
    df_zscores['duration_ms'] = zscore(df['duration_ms'])
    df_zscores['time_to_next_call_ms'] = zscore(df['time_to_next_call_ms'])
    df_zscores['min_freq'] = zscore(df['min_freq'])
    df_zscores['max_freq'] = zscore(df['max_freq'])
    df_zscores['max_energy_freq'] = zscore(df['max_energy_freq'])
    df_zscores['slope'] = zscore(df['slope'])

    duration_outliers = df_zscores[abs(df_zscores['duration_ms']) > 3].index.tolist()
    time_to_next_call_ms_outliers = df_zscores[abs(df_zscores['time_to_next_call_ms']) > 3].index.tolist()
    min_freq_outliers = df_zscores[abs(df_zscores['min_freq']) > 3].index.tolist()
    max_freq_outliers = df_zscores[abs(df_zscores['max_freq']) > 3].index.tolist()
    max_energy_freq_outliers = df_zscores[abs(df_zscores['max_energy_freq']) > 3].index.tolist()
    slope_outliers = df_zscores[abs(df_zscores['slope']) > 3].index.tolist()

    df3 = df.copy()
    for outlier in duration_outliers:
        df3.loc[outlier, 'duration_ms'] = np.nan
    for outlier in time_to_next_call_ms_outliers:
        df3.loc[outlier, 'time_to_next_call_ms'] = np.nan
    for outlier in min_freq_outliers:
        df3.loc[outlier, 'min_freq'] = np.nan
    for outlier in max_freq_outliers:
        df3.loc[outlier, 'max_freq'] = np.nan
    for outlier in max_energy_freq_outliers:
        df3.loc[outlier, 'max_energy_freq'] = np.nan
    for outlier in slope_outliers:
        df3.loc[outlier, 'slope'] = np.nan


    # Final statistics on the bat pass
    # Generate key features from this bat pass and save in a dictionary
    avg_duration_ms = df3['duration_ms'].mean()
    avg_ici = df3['time_to_next_call_ms'].mean()
    avg_min_freq = df3['min_freq'].mean() / 1000
    avg_max_freq = df3['max_freq'].mean() / 1000
    avg_freq_of_most_energy = df3['max_energy_freq'].mean() / 1000
    avg_slope = df3['slope'].mean()
    bat_pass_features = {
        'filename': filename,
        'duration_ms': avg_duration_ms,
        'ici_ms': avg_ici,
        'min_freq': avg_min_freq,
        'max_freq': avg_max_freq,
        'freq_of_most_energy': avg_freq_of_most_energy,
        'slope': avg_slope,
    }
    print(f' Bat pass features: {filename}')
    print(f'Number of calls {len(calls)}')
    print(f'Average call duration: {avg_duration_ms:.2f} ms')
    print(f'Average ICI: {avg_ici:.2f} ms')
    print(f'Average min frequency: {avg_min_freq:.2f} kHz')
    print(f'Average max frequency: {avg_max_freq:.2f} kHz')
    print(f'Average frequency with most energy: {avg_freq_of_most_energy:.2f} kHz')
    print(f'Average call slope: {avg_slope:.2f} Hz/ms')

    # Export results to csv
    '''
    columns=['filename','duration_ms','ici_ms','min_freq','max_freq','freq_of_most_energy','slope']
    results = pd.DataFrame([bat_pass_features], columns=columns)
    results.to_csv("data/output/bats/output.csv", mode="a", header=True, index=False)
    '''

  except Exception as e:
    print("Error: ", e)



