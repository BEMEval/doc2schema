import os
import json
import tomllib
import xml.etree.ElementTree as ET
from typing import Dict, Tuple, Union


def calculate_key_value_overlap(
    reference_file: str,
    comparison_files: Dict[str, str],
    file_type: str = "xml"
) -> Dict[str, Tuple[int, int, float]]:
    """
    Calculate the Key–Value Overlap Rate (KVOR) between a reference structured file 
    (e.g., TOML, JSON, or XML) and one or more model-generated comparison files.
    
    This metric quantifies how closely the key–value pairs in each generated file 
    match those in the reference file, serving as an indicator of model accuracy 
    in schema-based data extraction and conversion tasks.

    ----------
    Parameters
    ----------
    reference_file : str
        Path to the ground-truth structured data file (TOML, JSON, or XML).
        This file defines the correct schema and values for comparison.

    comparison_files : Dict[str, str]
        A dictionary mapping descriptive names (e.g., "GPT5_ZeroShot", "Gemini_FewShot")
        to file paths of the generated outputs to be evaluated against the reference.

    file_type : str, optional
        The format of the files to be parsed. Accepted values are:
            - "toml" : for TOML-formatted reference/comparison files.
            - "json" : for JSON-formatted files.
            - "xml"  : for XML-formatted files.
        Default is "xml".

    ----------
    Returns
    ----------
    results : Dict[str, Tuple[int, int, float]]
        A dictionary where each key corresponds to a comparison file name and 
        each value is a tuple:
            (total_reference_keys, correctly_matched_key_value_pairs, key_value_overlap_rate)

        Example:
            {
                "Gemini_ZeroShot": (483, 411, 0.851),
                "GPT5_ZeroShot": (483, 232, 0.480)
            }

    ----------
    Notes
    ----------
    - The Key–Value Overlap Rate is computed as:
          KVOR = (# of correctly matched key–value pairs) / (# of total keys in reference)
    - Nested structures are recursively flattened before comparison.
    - String comparisons are exact; normalization (e.g., units, case, whitespace)
      can be added depending on schema requirements.
    - This function assumes that all comparison files share the same schema structure
      and that key names correspond across files.

    ----------
    Example Usage
    ----------
    results = calculate_key_value_overlap(
        reference_file="iunit.toml",
        comparison_files={
            "Gemini_ZeroShot": "Gemini_ZeroShot_epc_iUnit.json",
            "GPT5_ZeroShot": "iunit_epc_GPT5_zero shot.json"
        },
        file_type="json"
    )
    
    print(results)
    # Output → {'Gemini_ZeroShot': (483, 411, 0.851), 'GPT5_ZeroShot': (483, 232, 0.480)}
    
    """

    def flatten_dict(d, parent_key="", sep="/"):
        """Recursively flatten nested dicts/lists into key paths."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                for i, item in enumerate(v):
                    if isinstance(item, dict):
                        items.extend(flatten_dict(item, f"{new_key}[{i}]", sep=sep).items())
                    else:
                        items.append((f"{new_key}[{i}]", item))
            else:
                items.append((new_key, v))
        return dict(items)

    def flatten_xml(element, path=""):
        """Flatten XML tree into key paths."""
        items = {}
        for child in element:
            tag = child.tag.split("}")[-1]
            child_path = f"{path}/{tag}" if path else tag
            if len(child) == 0 and (child.text and child.text.strip()):
                items[child_path] = child.text.strip()
            else:
                items.update(flatten_xml(child, child_path))
        return items

    # Load reference file
    if file_type == "toml":
        with open(reference_file, "rb") as f:
            ref_data = tomllib.load(f)
        ref_dict = flatten_dict(ref_data)

    elif file_type == "json":
        with open(reference_file, "r", encoding="utf-8") as f:
            ref_data = json.load(f)
        ref_dict = flatten_dict(ref_data)

    elif file_type == "xml":
        tree = ET.parse(reference_file)
        ref_dict = flatten_xml(tree.getroot())

    else:
        raise ValueError("Unsupported file_type. Use 'toml', 'json', or 'xml'.")

    ref_keys = set(ref_dict.keys())

    # Compare with each model-generated file
    results = {}
    for name, path in comparison_files.items():
        try:
            if file_type == "toml":
                with open(path, "rb") as f:
                    cmp_data = tomllib.load(f)
                cmp_dict = flatten_dict(cmp_data)
            elif file_type == "json":
                with open(path, "r", encoding="utf-8") as f:
                    cmp_data = json.load(f)
                cmp_dict = flatten_dict(cmp_data)
            elif file_type == "xml":
                cmp_dict = flatten_xml(ET.parse(path).getroot())
            else:
                raise ValueError(f"Unsupported file type for {path}")

            correct = sum(
                1 for key in cmp_dict if key in ref_dict and str(cmp_dict[key]) == str(ref_dict[key])
            )
            overlap_rate = correct / len(ref_keys) if ref_keys else 0.0

            results[name] = (len(ref_keys), correct, round(overlap_rate, 3))

        except Exception as e:
            results[name] = (len(ref_keys), 0, f"Error: {e}")

    return results
