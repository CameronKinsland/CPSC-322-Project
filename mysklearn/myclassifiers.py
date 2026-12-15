import numpy as np

from mysklearn import myutils
from mysklearn import decisiontreeutils as dtutils
import os
from graphviz import Digraph

# PA5 classifiers
from mysklearn.mysimplelinearregressor import MySimpleLinearRegressor

class MySimpleLinearRegressionClassifier:
    """Represents a simple linear regression classifier that discretizes
        predictions from a simple linear regressor (see MySimpleLinearRegressor).

    Attributes:
        discretizer(function): a function that discretizes a numeric value into
            a string label. The function's signature is func(obj) -> obj
        regressor(MySimpleLinearRegressor): the underlying regression model that
            fits a line to x and y data

    Notes:
        Terminology: instance = sample = row and attribute = feature = column
    """

    def __init__(self, discretizer, regressor=None):
        """Initializer for MySimpleLinearClassifier.

        Args:
            discretizer(function): a function that discretizes a numeric value into
                a string label. The function's signature is func(obj) -> obj
            regressor(MySimpleLinearRegressor): the underlying regression model that
                fits a line to x and y data (None if to be created in fit())
        """
        self.discretizer = discretizer
        self.regressor = regressor

    def fit(self, X_train, y_train):
        """Fits a simple linear regression line to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples
        """
        self.regressor = MySimpleLinearRegressor()
        self.regressor.fit(X_train, y_train)

    def predict(self, X_test):
        """Makes predictions for test samples in X_test by applying discretizer
            to the numeric predictions from regressor.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        pred = self.regressor.predict(X_test) # type: ignore
        disc_pred = []
        for y in pred:
            disc_val = self.discretizer(y)
            disc_pred.append(disc_val)
        return disc_pred

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            closest_distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """
        # The math is the same as our test function. This
        # is a straightforward algorithm
        closest_distances = []
        neighbor_indices = []
        for test_instance in X_test:
            all_distances = myutils.compute_distances(test_instance, self.X_train)[0]
            k_closest_indices = myutils.find_lowest_n_distances(self.n_neighbors, all_distances)
            k_closest_distances = [all_distances[index] for index in k_closest_indices]
            closest_distances.append(k_closest_distances)
            neighbor_indices.append(k_closest_indices)
        return closest_distances, neighbor_indices

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        temp, neighbor_indices = self.kneighbors(X_test)
        for indices in neighbor_indices:
            neighbor_labels = [self.y_train[index] for index in indices] # type: ignore
            # Find the label with the most occurences
            most_common_label = max(set(neighbor_labels), key=neighbor_labels.count)
            y_predicted.append(most_common_label)
        return y_predicted

class MyDummyClassifier:
    """Represents a "dummy" classifier using the "most_frequent" strategy.
        The most_frequent strategy is a Zero-R classifier, meaning it ignores
        X_train and produces zero "rules" from it. Instead, it only uses
        y_train to see what the most frequent class label is. That is
        always the dummy classifier's prediction, regardless of X_test.

    Attributes:
        most_common_label(obj): whatever the most frequent class label in the
            y_train passed into fit()

    Notes:
        Loosely based on sklearn's DummyClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html
    """
    def __init__(self):
        """Initializer for DummyClassifier.

        """
        self.most_common_label = None

    def fit(self, X_train, y_train):
        """Fits a dummy classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Zero-R only predicts the most frequent class label, this method
                only saves the most frequent class label.
        """
        self.most_common_label = max(set(y_train), key=y_train.count)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        for i in range(len(X_test)):
            y_predicted.append(self.most_common_label)
        return y_predicted
    
# PA6 Classifier
class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        # Use the helper functions
        self.priors = myutils.compute_prior_probabilities(y_train)
        self.conditionals = myutils.compute_conditional_probabilities(X_train, y_train)

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []
        # For each instance, iterate through the training dictionary
        # to find the corresponding probabilities
        # P(class|X_test_i) is proportional to product(P(X_test_i|class))*P(class)
        for instance in X_test:
            best_label = None # overwrite this as it iterates
            best_score = -1 # overwrite this with greater scores
            for label in self.priors: # type: ignore
                # P(class | instance) is proportional P(class) * product(P(att_value|class))
                score = self.priors[label] # prior probability # type: ignore
                for key, attribute in enumerate(instance):
                    # multiply by each corresponding conditional probability
                    # the key corresponds to the attribute's column index, and 
                    # attribute is the value for this instance
                    score *= self.conditionals[key][label].get(attribute, 0) # type: ignore
                if score > best_score:
                    best_score = score
                    best_label = label
            y_predicted.append(best_label)
        return y_predicted

# PA7 Solution
class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train

        # default attribute names based on indices: "att0", "att1", ...
        n_features = len(X_train[0])
        attribute_names = [f"att{i}" for i in range(n_features)]

        # the utility functions expect full dataset for partitioning by lowest entropy
        # and a header whose last entry is the class label name
        header = attribute_names + ["class"]
        data = [list(x) + [y] for x, y in zip(X_train, y_train)]

        # attribute domains: the valid values for each attribute, in sorted order
        attribute_domains = {}
        for i, name in enumerate(attribute_names):
            attribute_domains[name] = sorted(set(x[i] for x in X_train))
        attribute_domains["class"] = sorted(set(y_train))

        self.tree = dtutils.tdidt(header, attribute_domains, data, list(attribute_names))
        return self.tree

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        # the tree uses default attribute names, so define header as the default attribute names
        n_features = len(X_test[0]) if len(X_test) > 0 else 0
        header = [f"att{i}" for i in range(n_features)]

        y_predicted = []
        for instance in X_test:
            y_predicted.append(dtutils.tdidt_predict(header, self.tree, instance))
        return y_predicted

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        # Use a recursive helper function to iterate through the decision tree
        rules = []
        dtutils.collect_rules(node=self.tree, conditions=[], attribute_names=attribute_names, class_name=class_name, rules=rules)
        for rule in rules:
            print(rule)
        return

class MyRandomForestClassifier():
    """Represents a random forest classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self, N_estimators=20, M_top_estimators = 7, F_features=2, random_state=None):
        """Initializer for MyRandomForestClassifier.

        Args:
            N_estimators(int): The number of trees to be generated
            M_top_estimators: The number of top trees in the forest; decided 
                by out-of-bag accuracy.
            F_features(int or None): The number of randomly chosen candidate
                attributes considered at each split.
            random_state(int or None): Seed for reproducible bootstrapping and
                feature sampling.
        """
        if M_top_estimators > N_estimators:
            raise ValueError(
                f"M_top_estimators ({M_top_estimators}) must be less than or equal to "
                f"N_estimators ({N_estimators})"
            )
        self.N_estimators = N_estimators
        self.M_top_estimators = M_top_estimators
        self.F_features = F_features
        self.random_state = random_state
        self.X_train = None
        self.y_train = None
        self.trees = []  # list of fitted tree models (the M_top_estimators kept)
        self.oob_accuracies = []  # out-of-bag accuracy of each kept tree
        self.n_features = None  # number of attributes seen in fit()

    def fit(self, X_train, y_train):
        """Fits the random forest to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            For each of N_estimators trees: draw a bootstrap sample of the training
                data, then build a decision tree on it where each split considers
                only a random subset of F_features attributes.
            Each tree's out-of-bag accuracy is computed on the training rows not in its
                bootstrap sample (0.0 if there are none).
            Keep the M_top_estimators trees with the highest out-of-bag accuracy in the
                trees attribute (ties go to the tree generated first). The out-of-bag
                accuracies of the kept trees are stored in the oob_accuracies attribute.
        """
        # Generate random decision trees and append them to the list of trees
        self.X_train = X_train
        self.y_train = y_train
        rng = np.random.RandomState(self.random_state)
        # (Same as MyDecisionTreeClassifier) default attribute names based
        # on indices: "att0", "att1", ...
        n_samples = len(X_train)
        n_features = len(X_train[0])
        self.n_features = n_features  # used by predict() to check test width
        attribute_names = [f"att{i}" for i in range(n_features)]
        header = attribute_names + ["class"]

        # attribute domains come from the full training set
        attribute_domains = {}
        for i, name in enumerate(attribute_names):
            attribute_domains[name] = sorted(set(x[i] for x in X_train))
        attribute_domains["class"] = sorted(set(y_train))

        # one (tree, out-of-bag accuracy) pair per generated tree
        candidates = []
        for _ in range(self.N_estimators):
            # bootstrap: draw row indices with replacement; undrawn rows are out-of-bag
            sample_idx = rng.randint(0, n_samples, n_samples)
            in_bag = set(sample_idx.tolist())
            oob_idx = [i for i in range(n_samples) if i not in in_bag]
            data = [list(X_train[i]) + [y_train[i]] for i in sample_idx]

            # build the tree; each split only considers F_features random attributes
            tree = dtutils.tdidt(header, attribute_domains, data, list(attribute_names),
                                 n_candidates=self.F_features, rng=rng)

            # out-of-bag accuracy; a None prediction (unseen value) counts as wrong
            if oob_idx:
                correct = sum(1 for i in oob_idx
                              if dtutils.tdidt_predict(header, tree, X_train[i]) == y_train[i])
                oob_acc = correct / len(oob_idx)
            else:
                oob_acc = 0.0
            candidates.append((tree, oob_acc))

        # Select the best trees; reset first so refitting does not accumulate trees
        self.trees = []
        self.oob_accuracies = []
        candidates.sort(key=lambda x:x[1], reverse=True)
        for i in range(self.M_top_estimators):
            self.trees.append(candidates[i][0])
            self.oob_accuracies.append(candidates[i][1])
        return self.trees

    def predict(self, X_test):
        """Makes predictions for test instances in X_test by simple majority vote
        across the M_top_estimators trees kept in the trees attribute.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_pred(list of obj): The predicted target y values (parallel to X_test)
        """
        # predict requires a fitted forest
        if not self.trees:
            raise ValueError("fit() must be called before predict()")

        # test rows must have the same number of attributes as the training rows
        for x in X_test:
            if len(x) != self.n_features:
                raise ValueError(
                    f"expected {self.n_features} attributes per instance, got {len(x)}"
                )

        # the trees use default attribute names, so define header as the default attribute names
        header = [f"att{i}" for i in range(self.n_features)] # type: ignore

        instance_pred_results = [] # temp list for each tree's prediction per instance
        y_pred = [] # final prediction list
        for x in X_test:
            for tree in self.trees:
                instance_pred_results.append(dtutils.tdidt_predict(header, tree, x))
            y_pred.append(dtutils.simple_majority_vote(instance_pred_results))
            instance_pred_results = []
        return y_pred

    def tree_viz(self, header, show = False):
        '''
        Generates a Graphviz .dot file and a PDF file to visualize the decision trees
        in the random forest. Can also show the visualizations.

        Args:
            header(list): list of attributes
            show(boolean): shows visualizations directly if true
        '''
        if not self.trees:
            raise ValueError("fit() must be called before tree_viz()")

        # Directory for visualizations
        out_dir = "tree_viz"
        os.makedirs(out_dir, exist_ok=True)

        # Make a diagram for each tree
        for i, tree in enumerate(self.trees):
            dot = Digraph(name=f"tree_{i}", graph_attr={"rankdir": "TB"})

            # walk the nested-list tree; each node gets a unique id based on its associated attribute
            def add(node):
                node_id = f"n{dot_counter[0]}"
                dot_counter[0] += 1
                if node[0] == "Leaf":
                    # leaf: label and how many training rows reached it out of the total
                    dot.node(node_id, f"{node[1]} ({node[2]}/{node[3]})", shape="ellipse")
                    return node_id
                # attribute node: a diamond labelled with the real attribute name from header;
                # the tree stores "attN", so N is the column index in header
                attr_index = int(str(node[1])[3:])
                dot.node(node_id, str(header[attr_index]), shape="diamond")
                for value_node in node[2:]:
                    child_id = add(value_node[2])
                    # edge label is the attribute value that leads to the child
                    dot.edge(node_id, child_id, label=str(value_node[1]))
                return node_id

            dot_counter = [0]
            add(tree)

            # save the Graphviz source, then render it to PDF (and open it if show=True)
            dot.save(os.path.join(out_dir, f"tree_{i}.dot"))
            dot.render(os.path.join(out_dir, f"tree_{i}"), format="pdf", cleanup=True, view=show)