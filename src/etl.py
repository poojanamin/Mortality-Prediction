import utils
import pandas as pd
import numpy as np

# PLEASE USE THE GIVEN FUNCTION NAME, DO NOT CHANGE IT

def read_csv(filepath):
    
    '''
    TODO: This function needs to be completed.
    Read the events.csv, mortality_events.csv and event_feature_map.csv files into events, mortality and feature_map.
    
    Return events, mortality and feature_map
    '''

    events = pd.read_csv(filepath + 'events.csv')
    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')
    

    mortality = pd.read_csv(filepath + 'mortality_events.csv')
    mortality['timestamp'] = pd.to_datetime(mortality['timestamp'], errors='coerce')


    feature_map = pd.read_csv(filepath + 'event_feature_map.csv')

    return events, mortality, feature_map


def calculate_index_date(events, mortality, deliverables_path):
    
    '''
    TODO: This function needs to be completed.

    Refer to instructions in Q3 a

    Suggested steps:
    1. Create list of patients alive ( mortality_events.csv only contains information about patients deceased)
    2. Split events into two groups based on whether the patient is alive or deceased
    3. Calculate index date for each patient
    
    IMPORTANT:
    Save indx_date to a csv file in the deliverables folder named as etl_index_dates.csv. 
    Use the global variable deliverables_path while specifying the filepath. 
    Each row is of the form patient_id, indx_date.
    The csv file should have a header 
    For example if you are using Pandas, you could write: 
        indx_date.to_csv(deliverables_path + 'etl_index_dates.csv', columns=['patient_id', 'indx_date'], index=False)

    Return indx_date
    '''
  
    events = events.copy()
    mortality = mortality.copy()
    events['timestamp'] = pd.to_datetime(events['timestamp'], errors='coerce')
    mortality['timestamp'] = pd.to_datetime(mortality['timestamp'], errors='coerce')


    dead = mortality[['patient_id', 'timestamp']].rename(columns={'timestamp': 'death_ts'})
    dead['indx_date'] = dead['death_ts'] - pd.Timedelta(days=30)
    dead = dead[['patient_id', 'indx_date']]


    last_evt = events.groupby('patient_id')['timestamp'].max().rename('indx_date').reset_index()


    dead_ids = set(mortality['patient_id'].unique())
    alive_idx = last_evt[~last_evt['patient_id'].isin(dead_ids)]


    indx_date = pd.concat([dead, alive_idx], axis=0, ignore_index=True)
    indx_date = indx_date.sort_values('patient_id').reset_index(drop=True)


    indx_date.to_csv(
        deliverables_path + 'etl_index_dates.csv',
        columns=['patient_id', 'indx_date'],
        index=False
    )
    return indx_date



def filter_events(events, indx_date, deliverables_path):
    
    '''
    TODO: This function needs to be completed.

    Refer to instructions in Q3 b

    Suggested steps:
    1. Join indx_date with events on patient_id
    2. Filter events occuring in the observation window(IndexDate-2000 to IndexDate)
    
    
    IMPORTANT:
    Save filtered_events to a csv file in the deliverables folder named as etl_filtered_events.csv. 
    Use the global variable deliverables_path while specifying the filepath. 
    Each row is of the form patient_id, event_id, value.
    The csv file should have a header 
    For example if you are using Pandas, you could write: 
        filtered_events.to_csv(deliverables_path + 'etl_filtered_events.csv', columns=['patient_id', 'event_id', 'value'], index=False)

    Return filtered_events
    '''


    OBS_DAYS = 2000


    joined = events.merge(indx_date, on='patient_id', how='left')


    lower = joined['indx_date'] - pd.Timedelta(days=OBS_DAYS)
    upper = joined['indx_date']
    in_window = (joined['timestamp'] >= lower) & (joined['timestamp'] <= upper)

  
    filtered = joined.loc[in_window, ['patient_id', 'event_id', 'timestamp', 'value']].copy()


    filtered = filtered.sort_values(['patient_id', 'event_id', 'timestamp']).reset_index(drop=True)

    out_path = deliverables_path + 'etl_filtered_events.csv'
    filtered.to_csv(out_path, columns=['patient_id', 'event_id', 'value'], index=False)


    return filtered[['patient_id', 'event_id', 'value']]




def aggregate_events(filtered_events_df, mortality_df,feature_map_df, deliverables_path):
    
    '''
    TODO: This function needs to be completed.

    Refer to instructions in Q3 c

    Suggested steps:
    1. Replace event_id's with index available in event_feature_map.csv
    2. Remove events with n/a values
    3. Aggregate events using sum and count to calculate feature value
    4. Normalize the values obtained above using min-max normalization(the min value will be 0 in all scenarios)
    
    
    IMPORTANT:
    Save aggregated_events to a csv file in the deliverables folder named as etl_aggregated_events.csv. 
    Use the global variable deliverables_path while specifying the filepath. 
    Each row is of the form patient_id, event_id, value.
    The csv file should have a header .
    For example if you are using Pandas, you could write: 
        aggregated_events.to_csv(deliverables_path + 'etl_aggregated_events.csv', columns=['patient_id', 'feature_id', 'feature_value'], index=False)

    Return filtered_events
    '''
    df = filtered_events_df.copy()
    df = df.dropna(subset=['value'])
    df['prefix'] = df['event_id'].astype(str).str[:4].str.upper()
    diag_drug = (
        df[df['prefix'].isin(['DIAG', 'DRUG'])]
        .groupby(['patient_id', 'event_id'])['value']
        .sum()
        .reset_index(name='agg_value')
    )

    lab_df = df[df['prefix'].str.startswith('LAB', na=False)]
    lab_cnt = (
        lab_df.groupby(['patient_id', 'event_id'])
        .size()
        .reset_index(name='agg_value')
    )

    agg = pd.concat([diag_drug, lab_cnt], axis=0, ignore_index=True)

    fmap = feature_map_df[['idx', 'event_id']].drop_duplicates('event_id')
    agg = agg.merge(fmap, on='event_id', how='inner').rename(columns={'idx': 'feature_id'})

    fmax = agg.groupby('feature_id')['agg_value'].max().rename('fmax')
    agg = agg.merge(fmax, left_on='feature_id', right_index=True)
    agg['feature_value'] = (agg['agg_value'] / agg['fmax']).fillna(0.0)

    aggregated_events = agg[['patient_id', 'feature_id', 'feature_value']].copy()

    aggregated_events.to_csv(
        deliverables_path + 'etl_aggregated_events.csv',
        columns=['patient_id', 'feature_id', 'feature_value'],
        index=False
    )

    return aggregated_events

def create_features(events, mortality, feature_map):
    
    deliverables_path = '../deliverables/'

    #Calculate index date
    indx_date = calculate_index_date(events, mortality, deliverables_path)

    #Filter events in the observation window
    filtered_events = filter_events(events, indx_date,  deliverables_path)
    
    #Aggregate the event values for each patient 
    aggregated_events = aggregate_events(filtered_events, mortality, feature_map, deliverables_path)

    '''
    TODO: Complete the code below by creating two dictionaries - 
    1. patient_features :  Key - patient_id and value is array of tuples(feature_id, feature_value)
    2. mortality : Key - patient_id and value is mortality label
    '''
    patient_features = {}
    for pid, grp in aggregated_events.groupby('patient_id'):
        feats = [
            (int(fid), float(val))
            for fid, val in zip(grp['feature_id'], grp['feature_value'])
            if float(val) != 0.0
        ]
        feats.sort(key=lambda t: t[0])  
        patient_features[int(pid)] = feats

    dead_ids = set(mortality['patient_id'].unique())
    all_ids = set(events['patient_id'].unique())
    mortality = {int(pid): (1 if pid in dead_ids else 0) for pid in all_ids}


    return patient_features, mortality

def save_svmlight(patient_features, mortality, op_file, op_deliverable):
    
    '''
    TODO: This function needs to be completed

    Refer to instructions in Q3 d

    Create two files:
    1. op_file - which saves the features in svmlight format. (See instructions in Q3d for detailed explanation)
    2. op_deliverable - which saves the features in following format:
       patient_id1 label feature_id:feature_value feature_id:feature_value feature_id:feature_value ...
       patient_id2 label feature_id:feature_value feature_id:feature_value feature_id:feature_value ...  
    
    Note: Please make sure the features are ordered in ascending order, and patients are stored in ascending order as well.     
    '''
    pids = sorted(patient_features.keys())

    with open(op_file, 'wb') as deliverable1, open(op_deliverable, 'wb') as deliverable2:
        for pid in pids:
            feats = patient_features.get(pid, [])
            feats = sorted(
                [(int(i), float(v)) for i, v in feats if float(v) != 0.0],
                key=lambda t: t[0]
            )

            label = int(mortality.get(pid, 0))

            svmlight_parts = [str(label)] + [f"{i}:{v:.6f}" for i, v in feats]
            svmlight_line = " ".join(svmlight_parts) + "\n"
            deliverable1.write(svmlight_line.encode('UTF-8'))

            human_parts = [str(pid), str(label)] + [f"{i}:{v:.6f}" for i, v in feats]
            human_line = " ".join(human_parts) + "\n"
            deliverable2.write(human_line.encode('UTF-8'))

def main():
    train_path = '../data/train/'
    events, mortality, feature_map = read_csv(train_path)
    patient_features, mortality = create_features(events, mortality, feature_map)
    save_svmlight(patient_features, mortality, '../deliverables/features_svmlight.train', '../deliverables/features.train')

if __name__ == "__main__":
    main()