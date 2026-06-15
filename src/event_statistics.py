import time
import pandas as pd
import numpy as np

# PLEASE USE THE GIVEN FUNCTION NAME, DO NOT CHANGE IT

def read_csv(filepath):
    '''
    TODO : This function needs to be completed.
    Read the events.csv and mortality_events.csv files. 
    Variables returned from this function are passed as input to the metric functions.
    '''
    events = pd.read_csv(filepath + 'events.csv')
    mortality = pd.read_csv(filepath + 'mortality_events.csv')

    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')
    mortality['timestamp'] = pd.to_datetime(mortality['timestamp'], errors='coerce')

    return events, mortality

def event_count_metrics(events, mortality):
    '''
    TODO : Implement this function to return the event count metrics.
    Event count is defined as the number of events recorded for a given patient.
    '''
    dead_ids = set(mortality['patient_id'].unique())
    counts = events.groupby('patient_id').size()

    dead_counts = counts[counts.index.isin(dead_ids)]
    alive_counts = counts[~counts.index.isin(dead_ids)]
    
    avg_dead_event_count = float(dead_counts.mean()) if len(dead_counts) > 0 else 0.0
    max_dead_event_count = int(dead_counts.max()) if len(dead_counts) > 0 else 0
    min_dead_event_count = int(dead_counts.min()) if len(dead_counts) > 0 else 0
    avg_alive_event_count = float(alive_counts.mean()) if len(alive_counts) > 0 else 0.0
    max_alive_event_count = int(alive_counts.max()) if len(alive_counts) > 0 else 0
    min_alive_event_count = int(alive_counts.min()) if len(alive_counts) > 0 else 0

    return min_dead_event_count, max_dead_event_count, avg_dead_event_count, min_alive_event_count, max_alive_event_count, avg_alive_event_count

def encounter_count_metrics(events, mortality):
    '''
    TODO : Implement this function to return the encounter count metrics.
    Encounter count is defined as the count of unique dates on which a given patient visited the ICU. 
    '''
    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')

    events['date'] = events['timestamp'].dt.date

    encounter_counts = events.groupby('patient_id')['date'].nunique()

    dead_ids = set(mortality['patient_id'].unique())
    dead_encounter_counts = encounter_counts[encounter_counts.index.isin(dead_ids)]
    alive_encounter_counts = encounter_counts[~encounter_counts.index.isin(dead_ids)]

    avg_dead_encounter_count = float(dead_encounter_counts.mean()) if len(dead_encounter_counts) > 0 else 0.0
    max_dead_encounter_count = int(dead_encounter_counts.max()) if len(dead_encounter_counts) > 0 else 0
    min_dead_encounter_count = int(dead_encounter_counts.min()) if len(dead_encounter_counts) > 0 else 0
    avg_alive_encounter_count = float(alive_encounter_counts.mean()) if len(alive_encounter_counts) > 0 else 0.0
    max_alive_encounter_count = int(alive_encounter_counts.max()) if len(alive_encounter_counts) > 0 else 0
    min_alive_encounter_count = int(alive_encounter_counts.min()) if len(alive_encounter_counts) > 0 else 0

    return min_dead_encounter_count, max_dead_encounter_count, avg_dead_encounter_count, min_alive_encounter_count, max_alive_encounter_count, avg_alive_encounter_count

def record_length_metrics(events, mortality):
    '''
    TODO: Implement this function to return the record length metrics.
    Record length is the duration between the first event and the last event for a given patient. 
    '''
    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')

    span = events.groupby('patient_id')['timestamp'].agg(['min', 'max'])
    record_lengths = (span['max'] - span['min']).dt.days.fillna(0).astype(int)

    dead_ids = set(mortality['patient_id'].unique())
    dead_rec_lengths = record_lengths[record_lengths.index.isin(dead_ids)]
    alive_rec_lengths = record_lengths[~record_lengths.index.isin(dead_ids)]

    avg_dead_rec_len = float(dead_rec_lengths.mean()) if len(dead_rec_lengths) > 0 else 0.0
    max_dead_rec_len = int(dead_rec_lengths.max()) if len(dead_rec_lengths) > 0 else 0
    min_dead_rec_len = int(dead_rec_lengths.min()) if len(dead_rec_lengths) > 0 else 0
    avg_alive_rec_len = float(alive_rec_lengths.mean()) if len(alive_rec_lengths) > 0 else 0.0
    max_alive_rec_len = int(alive_rec_lengths.max()) if len(alive_rec_lengths) > 0 else 0
    min_alive_rec_len = int(alive_rec_lengths.min()) if len(alive_rec_lengths) > 0 else 0

    return min_dead_rec_len, max_dead_rec_len, avg_dead_rec_len, min_alive_rec_len, max_alive_rec_len, avg_alive_rec_len

def main():
    '''
    DO NOT MODIFY THIS FUNCTION.
    '''
    # You may change the following path variable in coding but switch it back when submission.
    train_path = '../data/train/'

    # DO NOT CHANGE ANYTHING BELOW THIS ----------------------------
    events, mortality = read_csv(train_path)

    #Compute the event count metrics
    start_time = time.time()
    event_count = event_count_metrics(events, mortality)
    end_time = time.time()
    print(("Time to compute event count metrics: " + str(end_time - start_time) + "s"))
    print(event_count)

    #Compute the encounter count metrics
    start_time = time.time()
    encounter_count = encounter_count_metrics(events, mortality)
    end_time = time.time()
    print(("Time to compute encounter count metrics: " + str(end_time - start_time) + "s"))
    print(encounter_count)

    #Compute record length metrics
    start_time = time.time()
    record_length = record_length_metrics(events, mortality)
    end_time = time.time()
    print(("Time to compute record length metrics: " + str(end_time - start_time) + "s"))
    print(record_length)
    
if __name__ == "__main__":
    main()
