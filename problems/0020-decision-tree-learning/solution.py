import math
import numpy as np
from collections import Counter

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    entropy=0
    values,counts=np.unique(labels,return_counts=True)
    for count in counts:
        entropy=entropy-((count/len(labels))*(math.log(count/len(labels))/math.log(2)))
    return entropy

def calculate_information_gain_for_one_feature(feature:np.array,target_feature):
    feature=np.array(feature)
    target_feature=np.array(target_feature)
    parent_entropy=calculate_entropy(target_feature.tolist())
    informations_gain=parent_entropy
    values=np.unique(feature)
    for value in values:
        y_subset=[]
        for i in range(len(feature)):
            if feature[i]==value:
                y_subset.append(target_feature[i])
        weight=(len(y_subset)/len(target_feature))
        entropy_subset=calculate_entropy(y_subset)
        informations_gain=informations_gain-weight*entropy_subset
    return informations_gain
        
        
        

def calculate_information_gain_for_list_of_atrributes(examples: list[dict], attr: list[str], target_attr: str):
    """Calculate the information gain of splitting on attr."""
    best_information_gain=-10000
    best_feature_to_split=None
    target_feature=[]
    for i in range(len(examples)):
        target_feature.append(examples[i][target_attr])
        
    for feature in attr:
        current_feature=[]
        for i in range(len(examples)):
            current_feature.append(examples[i][feature])
        informations_gain=calculate_information_gain_for_one_feature(np.array(current_feature),target_feature)
        if informations_gain>best_information_gain:
            best_information_gain=informations_gain
            best_feature_to_split=feature

    return best_information_gain,best_feature_to_split

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    
    target_feature = []
    current_feature = []

    for example in examples:
        target_feature.append(example[target_attr])
        current_feature.append(example[attr])

    return calculate_information_gain_for_one_feature(
        current_feature,
        target_feature
    )


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    labels=[]
    for example in examples:
        labels.append(example[target_attr])
    
    counts=Counter(labels)
    candidates=[]
    max_count=max(counts.values())
    
    for label,count in counts.items():
        if count==max_count:
            candidates.append(label)
    
    
    return sorted(candidates)[0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""

    labels = [example[target_attr] for example in examples]

    # Base case 1: all same class
    if len(set(labels)) == 1:
        return labels[0]

    # Base case 2: no attributes left
    if len(attributes) == 0:
        return majority_class(examples, target_attr)

    # Find best attribute
    best_attr = attributes[0]
    best_gain = calculate_information_gain(
        examples,
        best_attr,
        target_attr
    )

    for attr in attributes[1:]:
        gain = calculate_information_gain(
            examples,
            attr,
            target_attr
        )

        if gain > best_gain:
            best_gain = gain
            best_attr = attr

    tree = {best_attr: {}}

    # Process values in sorted order
    values = sorted(
        set(example[best_attr]
            for example in examples)
    )

    remaining_attributes = [
        attr for attr in attributes
        if attr != best_attr
    ]

    for value in values:

        subset = []

        for example in examples:
            if example[best_attr] == value:
                subset.append(example)

        if len(subset) == 0:
            tree[best_attr][value] = majority_class(
                examples,
                target_attr
            )
        else:
            tree[best_attr][value] = learn_decision_tree(
                subset,
                remaining_attributes,
                target_attr
            )

    return tree