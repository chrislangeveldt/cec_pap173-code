import numpy as np
import pandas as pd

def bp_extract_stats(df):
    safe_dict = {"__builtins__": {}, "array": np.array, "np": np, "None": None, "True": True, "False": False}

    stats_df = []
    for row_config in df.itertuples():
        env = row_config.environment
        mag = row_config.magnitude
        frequency = row_config.frequency
        trials = eval(row_config.trials, safe_dict)
        # trials = row_config.trials
        trials_df = pd.DataFrame(trials)

        train_metrics_all_trials = trials_df['train_metrics']
        val_metrics_all_trials = trials_df['val_metrics']
        test_metrics_all_trials = trials_df['test_results']
        for t_n, (train_metrics, val_metrics, test_metrics) in enumerate(zip(train_metrics_all_trials, val_metrics_all_trials, test_metrics_all_trials)):
            end_weight_vector = None
            for test_split_metrics in test_metrics:
                split = test_split_metrics['split']

                train_loss = train_metrics['loss']
                train_accuracy = train_metrics['accuracy']
                train_precision = train_metrics['precision']
                train_recall = train_metrics['recall']
                train_f1 = train_metrics['f1']

                val_loss = val_metrics['loss']
                val_accuracy = val_metrics['accuracy']
                val_precision = val_metrics['precision']
                val_recall = val_metrics['recall']
                val_f1 = val_metrics['f1']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision = test_split_metrics['precision']
                test_recall = test_split_metrics['recall']
                test_f1 = test_split_metrics['f1']

                iterations = len(train_metrics['losses_per_epoch'])
                training_time = train_metrics['training_time']

                start_train_loss = train_metrics['losses_per_epoch'][0]
                start_val_loss = val_metrics['losses_per_epoch'][0]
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
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'test_f1': test_f1,
                    
                    'start_train_loss': start_train_loss,
                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision': train_precision,
                    'train_recall': train_recall,
                    'train_f1': train_f1,

                    'start_val_loss': start_val_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy,
                    'val_precision': val_precision,
                    'val_recall': val_recall,
                    'val_f1': val_f1,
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
        test_precision_mean=('test_precision', 'mean'),
        test_precision_std=('test_precision', 'std'),
        test_recall_mean=('test_recall', 'mean'),
        test_recall_std=('test_recall', 'std'),
        test_f1_mean=('test_f1', 'mean'),
        test_f1_std=('test_f1', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()

    return stats_df, summary


def bp_re_extract_stats(df):
    safe_dict = {"__builtins__": {}, "array": np.array, "np": np, "None": None, "True": True, "False": False}

    stats_df = []
    for row_config in df.itertuples():
        env = row_config.environment
        mag = row_config.magnitude
        frequency = row_config.frequency
        trials = eval(row_config.trials, safe_dict)
        # trials = row_config.trials
        trials_df = pd.DataFrame(trials)

        train_metrics_all_trials = trials_df['train_metrics']
        val_metrics_all_trials = trials_df['val_metrics']
        test_metrics_all_trials = trials_df['test_results']
        for t_n, (train_metrics, val_metrics, test_metrics) in enumerate(zip(train_metrics_all_trials, val_metrics_all_trials, test_metrics_all_trials)):
            end_weight_vector = None
            for train_split_metrics, val_split_metrics, test_split_metrics in zip(train_metrics, val_metrics, test_metrics):
                split = train_split_metrics['split']

                train_loss = train_split_metrics['loss']
                train_accuracy = train_split_metrics['accuracy']
                train_precision = train_split_metrics['precision']
                train_recall = train_split_metrics['recall']
                train_f1 = train_split_metrics['f1']

                val_loss = val_split_metrics['loss']
                val_accuracy = val_split_metrics['accuracy']
                val_precision = val_split_metrics['precision']
                val_recall = val_split_metrics['recall']
                val_f1 = val_split_metrics['f1']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision = test_split_metrics['precision']
                test_recall = test_split_metrics['recall']
                test_f1 = test_split_metrics['f1']

                iterations = len(train_split_metrics['losses_per_epoch'])
                training_time = train_split_metrics['training_time']
                
                start_train_loss = train_split_metrics['losses_per_epoch'][0]
                start_val_loss = val_split_metrics['losses_per_epoch'][0]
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
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'test_f1': test_f1,
                    
                    'start_train_loss': start_train_loss,
                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision': train_precision,
                    'train_recall': train_recall,
                    'train_f1': train_f1,

                    'start_val_loss': start_val_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy,
                    'val_precision': val_precision,
                    'val_recall': val_recall,
                    'val_f1': val_f1,
                }
                stats_df.append(row)
            

    stats_df = pd.DataFrame(stats_df)
    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'drift_magnitude', 'drift_frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_precision_mean=('test_precision', 'mean'),
        test_precision_std=('test_precision', 'std'),
        test_recall_mean=('test_recall', 'mean'),
        test_recall_std=('test_recall', 'std'),
        test_f1_mean=('test_f1', 'mean'),
        test_f1_std=('test_f1', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()

    return stats_df, summary

def qso_extract_stats(df):
    safe_dict = {"__builtins__": {}, "array": np.array, "np": np, "None": None, "True": True, "False": False}

    stats_df = []
    for row_config in df.itertuples():
        env = row_config.environment
        mag = row_config.magnitude
        frequency = row_config.frequency
        trials = eval(row_config.trials, safe_dict)
        trials_df = pd.DataFrame(trials)

        train_metrics_all_trials = trials_df['train_metrics']
        val_metrics_all_trials = trials_df['val_metrics']
        test_metrics_all_trials = trials_df['test_metrics']
        stats_all_trials = trials_df['stats']
        for t_n, (train_metrics, val_metrics, test_metrics, stats) in enumerate(zip(train_metrics_all_trials, val_metrics_all_trials, test_metrics_all_trials, stats_all_trials)):
            end_weight_vector = None
            for train_split_metrics, val_split_metrics, test_split_metrics, split_stats in zip(train_metrics, val_metrics, test_metrics, stats):
                split = train_split_metrics['split']

                train_loss = train_split_metrics['loss']
                train_accuracy = train_split_metrics['accuracy']
                train_precision = train_split_metrics['precision']
                train_recall = train_split_metrics['recall']
                train_f1 = train_split_metrics['f1']

                val_loss = val_split_metrics['loss']
                val_accuracy = val_split_metrics['accuracy']
                val_precision = val_split_metrics['precision']
                val_recall = val_split_metrics['recall']
                val_f1 = val_split_metrics['f1']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision = test_split_metrics['precision']
                test_recall = test_split_metrics['recall']
                test_f1 = test_split_metrics['f1']

                iterations = len(split_stats['train_losses'])
                training_time = split_stats['training_time']
                
                start_train_loss = split_stats['train_losses'][0]
                start_val_loss = split_stats['val_losses'][0]
                if end_weight_vector is not None:
                    start_weight_vector = end_weight_vector
                else:
                    start_weight_vector = split_stats['attractor_positions'][0]
                end_weight_vector = split_stats['attractor_positions'][-1]
                attractor_moved = np.linalg.norm(np.array(end_weight_vector) - np.array(start_weight_vector))
                row = {
                    'environment': env,
                    'drift_magnitude': mag,
                    'drift_frequency': frequency,
                    'trial': t_n,
                    'split': split,

                    'iterations': iterations,
                    'training_time': training_time,
                    'attractor_moved': attractor_moved,

                    'test_loss': test_loss,
                    'test_accuracy': test_accuracy,
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'test_f1': test_f1,
                    
                    'start_train_loss': start_train_loss,
                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision': train_precision,
                    'train_recall': train_recall,
                    'train_f1': train_f1,

                    'start_val_loss': start_val_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy,
                    'val_precision': val_precision,
                    'val_recall': val_recall,
                    'val_f1': val_f1,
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
        test_precision_mean=('test_precision', 'mean'),
        test_precision_std=('test_precision', 'std'),
        test_recall_mean=('test_recall', 'mean'),
        test_recall_std=('test_recall', 'std'),
        test_f1_mean=('test_f1', 'mean'),
        test_f1_std=('test_f1', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()
    
    return stats_df, summary


def mqso_extract_stats(df_list):
    safe_dict = {"__builtins__": {}, "array": np.array, "np": np, "None": None, "True": True, "False": False}

    stats_df = []
    for df in df_list:
        for row in df.itertuples(index=False):
            row = row._asdict()
            t_n = row['trial']
            env = row['environment']
            mag = row['drift_magnitude']
            freq = row['drift_frequency']

            # for train_split_metrics, val_split_metrics, split_stats in zip(eval(row['train_metrics'], safe_dict), eval(row['val_metrics'], safe_dict), eval(row['stats'], safe_dict)):
            for train_split_metrics, val_split_metrics, test_split_metrics, split_stats in zip(eval(row['train_metrics'], safe_dict), eval(row['val_metrics'], safe_dict), eval(row['test_metrics'], safe_dict), eval(row['stats'], safe_dict)):
                split = train_split_metrics['split']

                train_loss = train_split_metrics['loss']
                train_accuracy = train_split_metrics['accuracy']
                train_precision = train_split_metrics['precision']
                train_recall = train_split_metrics['recall']
                train_f1 = train_split_metrics['f1']

                val_loss = val_split_metrics['loss']
                val_accuracy = val_split_metrics['accuracy']
                val_precision = val_split_metrics['precision']
                val_recall = val_split_metrics['recall']
                val_f1 = val_split_metrics['f1']

                test_loss = test_split_metrics['loss']
                test_accuracy = test_split_metrics['accuracy']
                test_precision = test_split_metrics['precision']
                test_recall = test_split_metrics['recall']
                test_f1 = test_split_metrics['f1']

                iterations = len(split_stats[0]['train_losses'])
                training_time = split_stats[0]['training_time']
                row = {
                    'environment': env,
                    'magnitude': mag,
                    'frequency': freq,
                    'trial': t_n,
                    'split': split,
                    'iterations': iterations,
                    'training_time': training_time,

                    'test_loss': test_loss,
                    'test_accuracy': test_accuracy,
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'test_f1': test_f1,

                    'train_loss': train_loss,
                    'train_accuracy': train_accuracy,
                    'train_precision': train_precision,
                    'train_recall': train_recall,
                    'train_f1': train_f1,

                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy,
                    'val_precision': val_precision,
                    'val_recall': val_recall,
                    'val_f1': val_f1,
                   
                }
                stats_df.append(row)
            
    stats_df = pd.DataFrame(stats_df)

    stats_df = stats_df.fillna(0)

    summary = stats_df.groupby(['environment', 'magnitude', 'frequency', 'split']).agg(
        test_loss_mean=('test_loss', 'mean'),
        test_loss_std=('test_loss', 'std'),
        test_accuracy_mean=('test_accuracy', 'mean'),
        test_accuracy_std=('test_accuracy', 'std'),
        test_precision_mean=('test_precision', 'mean'),
        test_precision_std=('test_precision', 'std'),
        test_recall_mean=('test_recall', 'mean'),
        test_recall_std=('test_recall', 'std'),
        test_f1_mean=('test_f1', 'mean'),
        test_f1_std=('test_f1', 'std'),
        train_loss_mean=('train_loss', 'mean'),
        train_loss_std=('train_loss', 'std'),
        training_time_mean=('training_time', 'mean'),
        training_time_std=('training_time', 'std'),
        iterations_mean=('iterations', 'mean'),
        iterations_std=('iterations', 'std'),
    ).reset_index().reset_index()
    return stats_df, summary
