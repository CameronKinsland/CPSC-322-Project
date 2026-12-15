import numpy as np
from mysklearn.myclassifiers import MyDecisionTreeClassifier
from mysklearn.myclassifiers import MyRandomForestClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

def test_decision_tree_classifier_fit():
    # interview dataset
    header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
    X_train_interview = [
        ["Senior", "Java", "no", "no"],
        ["Senior", "Java", "no", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Junior", "Python", "no", "no"],
        ["Junior", "R", "yes", "no"],
        ["Junior", "R", "yes", "yes"],
        ["Mid", "R", "yes", "yes"],
        ["Senior", "Python", "no", "no"],
        ["Senior", "R", "yes", "no"],
        ["Junior", "Python", "yes", "no"],
        ["Senior", "Python", "yes", "yes"],
        ["Mid", "Python", "no", "yes"],
        ["Mid", "Java", "yes", "no"],
        ["Junior", "Python", "no", "yes"]
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    # note: this tree uses the generic "att#" attribute labels because fit() does not and should not accept attribute names
    # note: the attribute values are sorted alphabetically
    tree_interview = \
            ["Attribute", "att0",
                ["Value", "Junior", 
                    ["Attribute", "att3",
                        ["Value", "no", 
                            ["Leaf", "True", 3, 5]
                        ],
                        ["Value", "yes", 
                            ["Leaf", "False", 2, 5]
                        ]
                    ]
                ],
                ["Value", "Mid",
                    ["Leaf", "True", 4, 14]
                ],
                ["Value", "Senior",
                    ["Attribute", "att2",
                        ["Value", "no",
                            ["Leaf", "False", 3, 5]
                        ],
                        ["Value", "yes",
                            ["Leaf", "True", 2, 5]
                        ]
                    ]
                ]
            ]
    dec_tree1 = MyDecisionTreeClassifier()
    dec_tree1.fit(X_train_interview, y_train_interview)
    test_tree_interview = dec_tree1.tree
    assert tree_interview == test_tree_interview

    # iPhone dataset
    header_iphone = ['standing', 'job_status', 'credit_rating', 'buys_iphone']
    X_train_iphone = [
        [1, 3, 'fair'],
        [1, 3, 'excellent'],
        [2, 3, 'fair'],
        [2, 2, 'fair'],
        [2, 1, 'fair'],
        [2, 1, 'excellent'],
        [2, 1, 'excellent'],
        [1, 2, 'fair'],
        [1, 1, 'fair'],
        [2, 2, 'fair'],
        [1, 2, 'excellent'],
        [2, 2, 'excellent'],
        [2, 3, 'fair'],
        [2, 2, 'excellent'],
        [2, 3, 'fair']
    ]
    y_train_iphone = [
        'no', 'no', 'yes', 'yes', 'yes', 
        'no', 'yes', 'no', 'yes', 'yes', 
        'yes', 'yes', 'yes', 'no', 'yes'
    ]

    tree_iphone = \
            ['Attribute', 'att0',
                ['Value', 1,
                    ['Attribute', 'att1',
                        ['Value', 1,
                            ['Leaf', 'yes', 1, 5]
                        ],
                        ['Value', 2,
                            ['Attribute', 'att2',
                                ['Value', 'excellent',
                                    ['Leaf', 'yes', 1, 2]
                                ],
                                ['Value', 'fair',
                                    ['Leaf', 'no', 1, 2]
                                ]
                            ]
                        ],
                        ['Value', 3,
                            ['Leaf', 'no', 2, 5]
                        ]
                    ]
                ],
                ['Value', 2,
                    ['Attribute', 'att2',
                        ['Value', 'excellent',
                            ['Leaf', 'no', 2, 4] # Case 3 is reached here because the 3 partition has no instances to partition further
                        ],
                        ['Value', 'fair',
                            ['Leaf', 'yes', 6, 10]
                        ]
                    ]
                ]
            ]
    dec_tree2 = MyDecisionTreeClassifier()
    dec_tree2.fit(X_train_iphone, y_train_iphone)
    test_tree_iphone = dec_tree2.tree
    assert tree_iphone == test_tree_iphone

def test_decision_tree_classifier_predict():
    # interview dataset
    header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
    X_train_interview = [
        ["Senior", "Java", "no", "no"],
        ["Senior", "Java", "no", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Junior", "Python", "no", "no"],
        ["Junior", "R", "yes", "no"],
        ["Junior", "R", "yes", "yes"],
        ["Mid", "R", "yes", "yes"],
        ["Senior", "Python", "no", "no"],
        ["Senior", "R", "yes", "no"],
        ["Junior", "Python", "yes", "no"],
        ["Senior", "Python", "yes", "yes"],
        ["Mid", "Python", "no", "yes"],
        ["Mid", "Java", "yes", "no"],
        ["Junior", "Python", "no", "yes"]
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    dec_tree1 = MyDecisionTreeClassifier()
    dec_tree1.fit(X_train_interview, y_train_interview)
    interview1 = [["Junior", "Java", "yes", "no"]]
    int1_actual = ['True']
    int1_pred = dec_tree1.predict(interview1)
    assert int1_actual == int1_pred
    interview2 = [["Junior", "Java", "yes", "yes"]]
    int2_actual = ['False']
    int2_pred = dec_tree1.predict(interview2)
    assert int2_actual == int2_pred

    header_iphone = ['standing', 'job_status', 'credit_rating', 'buys_iphone']
    X_train_iphone = [
        [1, 3, 'fair'],
        [1, 3, 'excellent'],
        [2, 3, 'fair'],
        [2, 2, 'fair'],
        [2, 1, 'fair'],
        [2, 1, 'excellent'],
        [2, 1, 'excellent'],
        [1, 2, 'fair'],
        [1, 1, 'fair'],
        [2, 2, 'fair'],
        [1, 2, 'excellent'],
        [2, 2, 'excellent'],
        [2, 3, 'fair'],
        [2, 2, 'excellent'],
        [2, 3, 'fair']
    ]
    y_train_iphone = [
        'no', 'no', 'yes', 'yes', 'yes', 
        'no', 'yes', 'no', 'yes', 'yes', 
        'yes', 'yes', 'yes', 'no', 'yes'
    ]

    dec_tree2 = MyDecisionTreeClassifier()
    dec_tree2.fit(X_train_iphone, y_train_iphone)
    iphone1 = [[2, 2, 'fair']]
    iphone1_actual = ['yes']
    iphone1_pred = dec_tree2.predict(iphone1)
    assert iphone1_actual == iphone1_pred
    iphone2 = [[1, 1, 'excellent']]
    iphone2_actual = ['yes']
    iphone2_pred = dec_tree2.predict(iphone2)
    assert iphone2_actual == iphone2_pred

# Random Forest Tests

# Helper: recursively checks one tree has the nested-list shape from decisiontreeutils:
# ["Attribute", name, ["Value", v, subtree], ...] or ["Leaf", label, count, total].
# Attribute names must be valid, and no attribute may repeat on a root-to-leaf path.
def assert_valid_tree(node, valid_attrs, used_on_path=()):
    if node[0] == "Leaf":
        assert len(node) == 4
        assert node[2] <= node[3]  # leaf count cannot exceed the node's total
        return
    assert node[0] == "Attribute"
    attr = node[1]
    assert attr in valid_attrs
    assert attr not in used_on_path
    for value_node in node[2:]:
        assert value_node[0] == "Value"
        assert_valid_tree(value_node[2], valid_attrs, used_on_path + (attr,))
def test_random_forest_classifier_fit():
    # interview dataset
    header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
    X_train_interview = [
        ["Senior", "Java", "no", "no"],
        ["Senior", "Java", "no", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Junior", "Python", "no", "no"],
        ["Junior", "R", "yes", "no"],
        ["Junior", "R", "yes", "yes"],
        ["Mid", "R", "yes", "yes"],
        ["Senior", "Python", "no", "no"],
        ["Senior", "R", "yes", "no"],
        ["Junior", "Python", "yes", "no"],
        ["Senior", "Python", "yes", "yes"],
        ["Mid", "Python", "no", "yes"],
        ["Mid", "Java", "yes", "no"],
        ["Junior", "Python", "no", "yes"]
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    N_EST = 20
    M_TOP = 7
    F = 2
    my_rfc = MyRandomForestClassifier(N_estimators=N_EST, M_top_estimators=M_TOP, F_features=F, random_state=0)
    my_rfc.fit(X_train_interview, y_train_interview)

    # Unfortunately, we cannot compare MyRandomForestClassifier's trees with sklearn's
    # trees as the random states will differ.
    # Let's instead validate the structure.

    # Verify that exactly M_TOP trees are kept, each with one out-of-bag accuracy
    assert len(my_rfc.trees) == M_TOP
    assert len(my_rfc.oob_accuracies) == M_TOP

    # Verify that out-of-bag accuracies are valid fractions, sorted best-first.
    # A tree with no out-of-bag rows scores 0.0 and is still ranked like any other.
    for acc in my_rfc.oob_accuracies:
        assert 0.0 <= acc <= 1.0
    assert my_rfc.oob_accuracies == sorted(my_rfc.oob_accuracies, reverse=True)

    # Verify that every kept tree is well-formed, uses only the forest's features, and
    # never splits on the same attribute twice along one path
    valid_attrs = ["att0", "att1", "att2", "att3"]
    for tree in my_rfc.trees:
        assert_valid_tree(tree, valid_attrs)

    # Verify that fit() stores the training data it was given
    assert my_rfc.X_train == X_train_interview
    assert my_rfc.y_train == y_train_interview

    # Verify that the same random_state gives the same kept trees (reproducibility)
    rerun = MyRandomForestClassifier(N_estimators=N_EST, M_top_estimators=M_TOP, F_features=F, random_state=0)
    rerun.fit(X_train_interview, y_train_interview)
    assert rerun.trees == my_rfc.trees
    assert rerun.oob_accuracies == my_rfc.oob_accuracies

def test_random_forest_classifier_predict():
    # interview dataset
        header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
        X_train_interview = [
            ["Senior", "Java", "no", "no"],
            ["Senior", "Java", "no", "yes"],
            ["Mid", "Python", "no", "no"],
            ["Junior", "Python", "no", "no"],
            ["Junior", "R", "yes", "no"],
            ["Junior", "R", "yes", "yes"],
            ["Mid", "R", "yes", "yes"],
            ["Senior", "Python", "no", "no"],
            ["Senior", "R", "yes", "no"],
            ["Junior", "Python", "yes", "no"],
            ["Senior", "Python", "yes", "yes"],
            ["Mid", "Python", "no", "yes"],
            ["Mid", "Java", "yes", "no"],
            ["Junior", "Python", "no", "yes"]
        ]
        y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

        N_EST = 20
        M_TOP = 7
        F = 2
        my_rfc = MyRandomForestClassifier(N_estimators=N_EST, M_top_estimators=M_TOP, F_features=F, random_state=0)
        my_rfc.fit(X_train_interview, y_train_interview)

        # sklearn's RandomForestClassifier needs numeric features, so encode the string
        # attributes as integers for the baseline only (our forest works on the raw strings)
        encoder = OrdinalEncoder()
        X_train_encoded = encoder.fit_transform(X_train_interview)

        # Use sklearn's Random Forest Classifier as the baseline comparator
        baseline_rfc = RandomForestClassifier(n_estimators=M_TOP, max_features=F, random_state=0)
        baseline_rfc.fit(X_train_encoded, y_train_interview)

        my_pred = my_rfc.predict(X_train_interview)
        baseline_pred = baseline_rfc.predict(X_train_encoded)

        # fraction of rows where the two forests agree 
        # NOTE: The forests are randomized differently, so the agreement threshold
        # is a little loose
        agreement = np.mean([m == b for m, b in zip(my_pred, baseline_pred)])
        assert agreement >= 0.9

def test_random_forest_classifier_tree_viz():
    # interview dataset
        header_interview = ["level", "lang", "tweets", "phd", "interviewed_well"]
        X_train_interview = [
            ["Senior", "Java", "no", "no"],
            ["Senior", "Java", "no", "yes"],
            ["Mid", "Python", "no", "no"],
            ["Junior", "Python", "no", "no"],
            ["Junior", "R", "yes", "no"],
            ["Junior", "R", "yes", "yes"],
            ["Mid", "R", "yes", "yes"],
            ["Senior", "Python", "no", "no"],
            ["Senior", "R", "yes", "no"],
            ["Junior", "Python", "yes", "no"],
            ["Senior", "Python", "yes", "yes"],
            ["Mid", "Python", "no", "yes"],
            ["Mid", "Java", "yes", "no"],
            ["Junior", "Python", "no", "yes"]
        ]
        y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

        N_EST = 20
        M_TOP = 7
        F = 2
        my_rfc = MyRandomForestClassifier(N_estimators=N_EST, M_top_estimators=M_TOP, F_features=F, random_state=0)
        my_rfc.fit(X_train_interview, y_train_interview)
        my_rfc.tree_viz(header_interview)