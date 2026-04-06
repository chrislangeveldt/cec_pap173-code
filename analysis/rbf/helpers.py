import numpy as np
import pandas as pd
import re

safe_dict = {"__builtins__": {}, "array": np.array, "np": np, "None": None, "True": True, "False": False} 

def bp_extract_stats(df):
    stats_df = []
    for _, row in df.iterrows():
        t_n = row['trial']
        env = row['environment']
        mag = row['drift_magnitude']
        freq = row['drift_frequency']
        # trials = row_config.trials

        train_metrics = eval(row['train_metrics'], safe_dict)
        test_metrics = eval(row['test_metrics'], safe_dict)
        stats = eval(row['stats'], safe_dict)

        # copy train_metrics until same length as test_metrics
        while len(train_metrics) < len(test_metrics):
            train_metrics.append(train_metrics[-1])
            stats.append(stats[-1])

        for train_split_metrics, test_split_metrics, split_stats in zip(train_metrics, test_metrics, stats):
            split = test_split_metrics['split']

            train_loss = train_split_metrics['loss']
            train_accuracy = train_split_metrics['accuracy']
            train_precision_weighted = train_split_metrics['precision_weighted']
            train_recall_weighted = train_split_metrics['recall_weighted']
            train_f1_weighted = train_split_metrics['f1_weighted']
            train_precision_macro = train_split_metrics['precision_macro']
            train_recall_macro = train_split_metrics['recall_macro']
            train_f1_macro = train_split_metrics['f1_macro']

            test_loss = test_split_metrics['loss']
            test_accuracy = test_split_metrics['accuracy']
            test_precision_weighted = test_split_metrics['precision_weighted']
            test_recall_weighted = test_split_metrics['recall_weighted']
            test_f1_weighted = test_split_metrics['f1_weighted']
            test_precision_macro = test_split_metrics['precision_macro']
            test_recall_macro = test_split_metrics['recall_macro']
            test_f1_macro = test_split_metrics['f1_macro']

            iterations = len(split_stats['train_losses'])
            training_time = split_stats['training_time']
            row = {
                'environment': env,
                'drift_magnitude': mag,
                'drift_frequency': freq,
                'trial': t_n,
                'split': split,
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'train_precision_weighted': train_precision_weighted,
                'train_recall_weighted': train_recall_weighted,
                'train_f1_weighted': train_f1_weighted,
                'train_precision_macro': train_precision_macro,
                'train_recall_macro': train_recall_macro,
                'train_f1_macro': train_f1_macro,
                'test_loss': test_loss,
                'test_accuracy': test_accuracy,
                'test_precision_weighted': test_precision_weighted,
                'test_recall_weighted': test_recall_weighted,
                'test_f1_weighted': test_f1_weighted,
                'test_precision_macro': test_precision_macro,
                'test_recall_macro': test_recall_macro,
                'test_f1_macro': test_f1_macro,
                'iterations': iterations,
                'training_time': training_time,
            }
            stats_df.append(row)
            

    stats_df = pd.DataFrame(stats_df)

    # replace NaN with 0
    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'drift_magnitude', 'drift_frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_f1_macro_mean=('test_f1_macro', 'mean'),
        test_f1_macro_std=('test_f1_macro', 'std'),
        test_f1_weighted_mean=('test_f1_weighted', 'mean'),
        test_f1_weighted_std=('test_f1_weighted', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()

    return stats_df, summary


def bp_re_extract_stats(df):
    stats_df = []
    for _, row in df.iterrows():
        t_n = row['trial']
        env = row['environment']
        mag = row['drift_magnitude']
        freq = row['drift_frequency']

        train_metrics = eval(row['train_metrics'], safe_dict)
        test_metrics = eval(row['test_metrics'], safe_dict)
        stats = eval(row['stats'], safe_dict)

        test_metrics = [m for m in test_metrics if m['split'] == 0]
        for i in range(len(test_metrics)):
            test_metrics[i]['split'] = i

        for train_split_metrics, test_split_metrics, split_stats in zip(train_metrics, test_metrics, stats):
            split = test_split_metrics['split']

            train_loss = train_split_metrics['loss']
            train_accuracy = train_split_metrics['accuracy']
            train_precision_weighted = train_split_metrics['precision_weighted']
            train_recall_weighted = train_split_metrics['recall_weighted']
            train_f1_weighted = train_split_metrics['f1_weighted']
            train_precision_macro = train_split_metrics['precision_macro']
            train_recall_macro = train_split_metrics['recall_macro']
            train_f1_macro = train_split_metrics['f1_macro']

            test_loss = test_split_metrics['loss']
            test_accuracy = test_split_metrics['accuracy']
            test_precision_weighted = test_split_metrics['precision_weighted']
            test_recall_weighted = test_split_metrics['recall_weighted']
            test_f1_weighted = test_split_metrics['f1_weighted']
            test_precision_macro = test_split_metrics['precision_macro']
            test_recall_macro = test_split_metrics['recall_macro']
            test_f1_macro = test_split_metrics['f1_macro']
            
            iterations = len(split_stats['train_losses'])
            training_time = split_stats['training_time']
            row = {
                'environment': env,
                'drift_magnitude': mag,
                'drift_frequency': freq,
                'trial': t_n,
                'split': split,
                'train_loss': train_loss,
                'train_accuracy': train_accuracy,
                'train_precision_weighted': train_precision_weighted,
                'train_recall_weighted': train_recall_weighted,
                'train_f1_weighted': train_f1_weighted,
                'train_precision_macro': train_precision_macro,
                'train_recall_macro': train_recall_macro,
                'train_f1_macro': train_f1_macro,
                'test_loss': test_loss,
                'test_accuracy': test_accuracy,
                'test_precision_weighted': test_precision_weighted,
                'test_recall_weighted': test_recall_weighted,
                'test_f1_weighted': test_f1_weighted,
                'test_precision_macro': test_precision_macro,
                'test_recall_macro': test_recall_macro,
                'test_f1_macro': test_f1_macro,
                'iterations': iterations,
                'training_time': training_time,
            }
            stats_df.append(row)
            

    stats_df = pd.DataFrame(stats_df)
    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'drift_magnitude', 'drift_frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_f1_macro_mean=('test_f1_macro', 'mean'),
        test_f1_macro_std=('test_f1_macro', 'std'),
        test_f1_weighted_mean=('test_f1_weighted', 'mean'),
        test_f1_weighted_std=('test_f1_weighted', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()

    return stats_df, summary



def qso_extract_stats(df_list):
    stats_df = []
    for df in df_list:
        t_n = -1
        for row in df.itertuples():
            t_n += 1
            env = row.environment
            mag = row.magnitude
            frequency = row.frequency

            txt_clean = re.sub(r" 'centroids':.*?,", "", row.trials, flags=re.DOTALL)
            trials = eval(txt_clean, safe_dict)
            
            end_weight_vector = None
            for train_split_metrics, test_split_metrics, split_stats in zip(trials['train_metrics'], trials['test_metrics'], trials['stats']):
                split = train_split_metrics['split']

                train_loss = train_split_metrics['loss']
                train_accuracy = train_split_metrics['accuracy']
                train_precision_weighted = train_split_metrics['precision_weighted']
                train_precision_macro = train_split_metrics['precision_macro']
                train_recall_weighted = train_split_metrics['recall_weighted']
                train_recall_macro = train_split_metrics['recall_macro']
                train_f1_weighted = train_split_metrics['f1_weighted']
                train_f1_macro = train_split_metrics['f1_macro']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision_weighted = test_split_metrics['precision_weighted']
                test_precision_macro = test_split_metrics['precision_macro']
                test_recall_weighted = test_split_metrics['recall_weighted']
                test_recall_macro = test_split_metrics['recall_macro']
                test_f1_weighted = test_split_metrics['f1_weighted']
                test_f1_macro = test_split_metrics['f1_macro']

                iterations = len(split_stats['train_losses'])
                training_time = split_stats['training_time']
                
                row = {
                    'environment': env,
                    'drift_magnitude': mag,
                    'drift_frequency': frequency,
                    'trial': t_n,
                    'split': split,

                    'iterations': iterations,
                    'training_time': training_time,

                    'test_loss': test_loss,
                    'test_accuracy': test_accuracy,
                    'test_precision_weighted': test_precision_weighted,
                    'test_precision_macro': test_precision_macro,
                    'test_recall_weighted': test_recall_weighted,
                    'test_recall_macro': test_recall_macro,
                    'test_f1_weighted': test_f1_weighted,
                    'test_f1_macro': test_f1_macro,

                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision_weighted': train_precision_weighted,
                    'train_precision_macro': train_precision_macro,
                    'train_recall_weighted': train_recall_weighted,
                    'train_recall_macro': train_recall_macro,
                    'train_f1_weighted': train_f1_weighted,
                    'train_f1_macro': train_f1_macro,
                }
                stats_df.append(row)
            
    stats_df = pd.DataFrame(stats_df)

    # replace NaN with 0
    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'drift_magnitude', 'drift_frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_f1_macro_mean=('test_f1_macro', 'mean'),
        test_f1_macro_std=('test_f1_macro', 'std'),
        test_f1_weighted_mean=('test_f1_weighted', 'mean'),
        test_f1_weighted_std=('test_f1_weighted', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()
    
    return stats_df, summary


def mqso_extract_stats(df_list):
    stats_df = []
    for df in df_list:
        for row in df.itertuples(index=False):
            row = row._asdict()
            t_n = row['trial']
            env = row['environment']
            mag = row['drift_magnitude']
            freq = row['drift_frequency']

            # for train_split_metrics, val_split_metrics, split_stats in zip(eval(row['train_metrics'], safe_dict), eval(row['val_metrics'], safe_dict), eval(row['stats'], safe_dict)):
            for train_split_metrics, test_split_metrics, split_stats in zip(eval(row['train_metrics'], safe_dict), eval(row['test_metrics'], safe_dict), eval(row['stats'], safe_dict)):
                split = train_split_metrics['split']

                train_loss = train_split_metrics['loss']
                train_accuracy = train_split_metrics['accuracy']
                train_precision_weighted = train_split_metrics['precision_weighted']
                train_recall_weighted = train_split_metrics['recall_weighted']
                train_f1_weighted = train_split_metrics['f1_weighted']
                train_precision_macro = train_split_metrics['precision_macro']
                train_recall_macro = train_split_metrics['recall_macro']
                train_f1_macro = train_split_metrics['f1_macro']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision_weighted = test_split_metrics['precision_weighted']
                test_recall_weighted = test_split_metrics['recall_weighted']
                test_f1_weighted = test_split_metrics['f1_weighted']
                test_precision_macro = test_split_metrics['precision_macro']
                test_recall_macro = test_split_metrics['recall_macro']
                test_f1_macro = test_split_metrics['f1_macro']

                iterations = len(split_stats[0]['train_losses'])
                training_time = split_stats[0]['training_time']
                row = {
                    'environment': env,
                    'drift_magnitude': mag,
                    'drift_frequency': freq,
                    'trial': t_n,
                    'split': split,
                    'iterations': iterations,
                    'training_time': training_time,

                    'test_loss': test_loss,
                    'test_accuracy': test_accuracy,
                    'test_precision_weighted': test_precision_weighted,
                    'test_recall_weighted': test_recall_weighted,
                    'test_f1_weighted': test_f1_weighted,
                    'test_precision_macro': test_precision_macro,
                    'test_recall_macro': test_recall_macro,
                    'test_f1_macro': test_f1_macro,

                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision_weighted': train_precision_weighted,
                    'train_recall_weighted': train_recall_weighted,
                    'train_f1_weighted': train_f1_weighted,
                    'train_precision_macro': train_precision_macro,
                    'train_recall_macro': train_recall_macro,
                    'train_f1_macro': train_f1_macro,
                }
                stats_df.append(row)
            
    stats_df = pd.DataFrame(stats_df)

    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'drift_magnitude', 'drift_frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_f1_macro_mean=('test_f1_macro', 'mean'),
        test_f1_macro_std=('test_f1_macro', 'std'),
        test_f1_weighted_mean=('test_f1_weighted', 'mean'),
        test_f1_weighted_std=('test_f1_weighted', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()
    return stats_df, summary
