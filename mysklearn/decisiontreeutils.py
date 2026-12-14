import math

# PA7
# From DecisionTreeFun
def compute_entropy(labels):
    '''
    Computes the Shannon entropy of the given label distribution

    Args:
        labels: list of class labels for a partition
    
    Returns:
        entropy: the Shannon entropy of the label distributions;
            0 means empty or pure partition
            1 means impure partition
    '''
    n = len(labels)
    if n == 0:
        return 0
    counts = {} # Dictionary of label counts
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    entropy = 0
    for count in counts.values():
        p = count / n
        entropy -= p * math.log2(p) # negative summation
    return entropy

def select_attribute(header, attribute_domains, instances, attributes):
    '''
    Selects the attribute with the lowest entropy to partition on. 
    (Lowest entropy means highest information gain.) Uses compute_entropy().

    Args:
        header: the header row of the dataset
        attribute_domains: the possible values of the attributes
        instances: the rows of the dataset
        attributes: the subset of header => the list of eligible attributes to 
            split on
    
    Returns:
        best_attribute: attribute to partition next
    '''
    # E_new = sum over the attribute's partitions of (|D_j| / |D|) * entropy(D_j)
    # select the available attribute with the smallest E_new (ties go to the earliest attribute by default)
    n = len(instances)
    best_attribute = None
    best_e_new = None
    for attribute in attributes:
        partitions = partition_instances(header, attribute_domains, instances, attribute)
        e_new = 0
        for att_partition in partitions.values():
            if len(att_partition) == 0:
                continue
            partition_labels = [instance[-1] for instance in att_partition]
            e_new += (len(att_partition) / n) * compute_entropy(partition_labels)
        if best_e_new is None or e_new < best_e_new:
            best_e_new = e_new
            best_attribute = attribute
    return best_attribute

def partition_instances(header, attribute_domains, instances, attribute):
    '''
    Groups instances by the given attribute's domain.

    Args:
        header: the header row of the dataset
        attribute_domains: the possible values of the attributes
        instances: the rows of the dataset
        attributes: the subset of header => the list of eligible attributes to 
            split on
    
    Returns:
        partitions: the groups of instances
    '''
    # this is group by attribute domain (not values of attribute in instances)
    # Returns a dictionary: {attribute_value: [instances]}
    att_index = header.index(attribute)
    att_domain = attribute_domains[attribute]
    partitions = {}
    for att_value in att_domain:
        partitions[att_value] = []
        for instance in instances:
            if instance[att_index] == att_value:
                partitions[att_value].append(instance)

    return partitions

def all_same_class(instances):
    '''
    Checks if the set of instances have the same label.

    Args:
        instances: the list of instances to check

    Returns:
        False: there are different labels
        True: all labels are the same
    '''
    # get the class label of the first instance.
    first_class = instances[0][-1]
    for instance in instances:
        # if any label differs, return False immediately.
        if instance[-1] != first_class:
            return False
        
    # if the loop completes without finding differences, return True.
    return True 

# Helper function for tdidt()
def majority_vote(header, attribute_domains, instances):
    '''
    Finds the most common class label among instances.

    Args:
        header: the header row of the dataset
        attribute_domains: the possible values of the attributes; the class label's
            domain is used for tie-breaking if the class label is in it
        instances: the list of instances to vote over

    Returns:
        winner: the majority class label (ties go to the label that comes first alphabetically);
        count: the number of instances with the winning label
    '''
    counts = {}
    for instance in instances:
        label = instance[-1]
        counts[label] = counts.get(label, 0) + 1

    # labels in alphabetical order for tie-breaking
    candidates = sorted(counts)

    # keep the first candidate with the highest count; ">" (not ">=") means earlier labels win ties
    winner = candidates[0]
    for label in candidates:
        if counts[label] > counts[winner]:
            winner = label

    return winner, counts[winner]

def tdidt(header, attribute_domains, current_instances, available_attributes, n_candidates=None, rng=None):
    '''
    Builds a decision tree using Top-Down Induction of Decision Trees. See comments from Professor Luitel.

    Args:
        header: the header row of the dataset
        attribute_domains: the possible values of the attributes
        current instances: the eligible rows of the dataset
        available attributes: the subset of header => the list of eligible attributes to
            split on
        n_candidates: (optional) if given, each node only considers a random subset of
            this many of the available attributes (used by random forests)
        rng: (optional) numpy RandomState used to draw the candidate subset; required
            when n_candidates is given
    '''
    #    Recursively building a decision tree using the TDIDT algorithm.

    #     1. Select the best attribute to split on and create an "Attribute" node.
    #     2. For each value of the selected attribute:
    #         a. Create a "Value" subtree.
    #         b. If all instances in this partition have the same class:
    #             - Append a "Leaf" node
    #         c. If there are no more attributes to select:
    #             - Append a "Leaf" node (handle clash w/majority vote leaf node)
    #         d. If the partition is empty:
    #             - Append a "Leaf" node (backtrack and replace attribute node with majority vote leaf node)
    #         e. Otherwise:
    #             - Recursively build another "Attribute" subtree for this partition
    #               and append it to the "Value" subtree.
    #     3. Append each "Value" subtree to the current "Attribute" node.
    #     4. Return the current tree (nested list structure).

    

    # print("available attributes:", available_attributes)
    
    # select an attribute to split on
    # optionally restrict this node to a random subset of candidate attributes
    candidates = available_attributes
    if n_candidates is not None and n_candidates < len(available_attributes):
        chosen = set(rng.choice(len(available_attributes), n_candidates, replace=False).tolist()) # type: ignore
        candidates = [a for i, a in enumerate(available_attributes) if i in chosen]
    split_attribute = select_attribute(header, attribute_domains, current_instances, candidates)
    # print("splitting on:", split_attribute)
    available_attributes.remove(split_attribute) # can't split on this attribute again in this subtree

    tree = ["Attribute", split_attribute]

    # group data by attribute domains (creates pairwise disjoint partitions)
    partitions = partition_instances(header, attribute_domains, current_instances, split_attribute)
    # print("partitions:", partitions)
    
    # for each partition, repeat unless one of the following occurs (base case)
    for att_value in sorted(partitions.keys()): # process in alphabetical order
        att_partition = partitions[att_value]
        value_subtree = ["Value", att_value]

        #    CASE 1: all class labels of the partition are the same
        # => make a leaf node
        if len(att_partition) > 0 and all_same_class(att_partition):
            leaf = ['Leaf', att_partition[0][-1], len(att_partition), len(current_instances)]
            value_subtree.append(leaf)
            tree.append(value_subtree)

        #    CASE 2: no more attributes to select (clash)
        # => handle clash w/majority vote leaf node
        elif len(att_partition) > 0 and len(available_attributes) == 0:
            winner, winner_count = majority_vote(header, attribute_domains, att_partition)
            leaf = ['Leaf', winner, winner_count, len(current_instances)]
            value_subtree.append(leaf)
            tree.append(value_subtree)

        #    CASE 3: no more instances to partition (empty partition)
        # => backtrack and replace attribute node with majority vote leaf node
        elif len(att_partition) == 0:
            # discard the attribute node built so far and return a majority-vote leaf
            # for the current instances instead; the caller attaches it under its Value node
            winner, winner_count = majority_vote(header, attribute_domains, current_instances)
            return ['Leaf', winner, winner_count, len(current_instances)]

        else:
            # none of base cases were true, recurse!!
            subtree = tdidt(header, attribute_domains, att_partition, available_attributes.copy(), n_candidates, rng)
            value_subtree.append(subtree)
            tree.append(value_subtree)
    return tree


def tdidt_predict(header, tree, instance):
    '''
    Go down the established decision tree using recursion
    and make a decision on the given instance.

    Args:
        header: the header row of the dataset
        tree: the decision tree
        instance: unseen instance whose label will be predicted
    
    Returns:
        label: predicted class label
    '''
    data_type = tree[0]

    # Base case: if this is a leaf, just return its class label
    if data_type == "Leaf":
        label = tree[1]
        return label
    
    # Recursive case:if we are here, this is an Attribute node
    attribute_name = tree[1]
    attribute_index = header.index(attribute_name)
    instance_value = instance[attribute_index]

    # Look for the matching value node
    for values in tree[2:]:
        value = values[1]
        subtree = values[2]
        
        if instance_value == value:
            return tdidt_predict(header, subtree, instance)

def collect_rules(node, conditions, attribute_names, class_name, rules):
    '''
    Recursively iterates through a decision tree to print every rule.

    Args:
        node: the current position in the tree
        condition: the list of 'name == value' strings
        attribute_names: the actual names of the attributes
        class_name: the label of the class for a rule
        rules: output list
    
    Returns:
        None: rules is continuously updated as the function is
            repeatedly called.
    '''
    if node[0] == 'Leaf':
        label = node[1]
        if conditions:
            rules.append('IF ' + ' AND '.join(conditions) + f' THEN {class_name} = {label}')
        else:
            rules.append(f'THEN {class_name} = {label}')
        return

    # Attribute node: use the attribute's display name, then visit each Value branch
    attribute = node[1]
    if attribute_names is None:
        name = attribute
    else:
        name = attribute_names[int(attribute[3:])]  # "att2" -> index 2

    for value_node in node[2:]:
        value = value_node[1]
        new_conditions = conditions + [f'{name} == {value}']
        collect_rules(value_node[2], new_conditions, attribute_names, class_name, rules)

def simple_majority_vote(results):
    '''
    Accepts a list of predicted results and returns the most common value

    Args:
        results: list of predicted results
    
    Returns:
        winner: most common value
    '''
    val_count = {}
    for y in results:
        if y in val_count:
            val_count[y] += 1
        else:
            val_count[y] = 1
    # same structure as majority_vote()
    candidates = sorted(val_count)
    winner = candidates[0]
    for label in candidates:
        if val_count[label] > val_count[winner]:
            winner = label
    return winner