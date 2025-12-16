"""
Utility functions for shot matching pipeline.
"""

import json
import numpy as np


def find_max_in_sequences(data, min_gap=3):
    """
    Find the maximum value in each sequence of non-zero values, where a sequence 
    is defined as a series of non-zero values separated by less than min_gap 
    consecutive zeros.
    
    Args:
        data (list): The input list of values.
        min_gap (int): The minimum number of consecutive zeros required to 
                      consider a new sequence.
        
    Returns:
        list: A list of tuples, where each tuple contains the index and value 
              of the maximum in a sequence.
    """
    max_in_sequences = []
    in_segment = False
    prev_value = 0
    max_value = 0
    max_index = 0
    zero_count = 0
    
    for i, value in enumerate(data):
        if value > 0:
            if not in_segment or value > prev_value:
                in_segment = True
                prev_value = value
                max_value = value
                max_index = i
            else:
                if value > max_value:
                    max_value = value
                    max_index = i
            zero_count = 0
        else:
            zero_count += 1
            if zero_count >= min_gap:
                if in_segment:
                    max_in_sequences.append((max_index, max_value))
                in_segment = False
                prev_value = 0
                max_value = 0
                max_index = 0
    
    if in_segment:
        max_in_sequences.append((max_index, max_value))
    
    return max_in_sequences


def write_json_row(path, row):
    """
    Writes a single JSON row to a file (JSONL format).
    
    Args:
        path (str): The path to the output JSON file.
        row (dict): The dictionary containing the data for a single row.
    """
    for key, value in row.items():
        if isinstance(value, np.float32):
            row[key] = str(value)
            
    with open(path, 'a') as jsonfile:
        json.dump(row, jsonfile)
        jsonfile.write('\n')

