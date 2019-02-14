# Supervised learning algorithms

## Naive Bayes

```
P(C): prior
P(Pos|C): sensitivity
P(Neg|C): specitivity

P(Pos,C) = P(C)*P(Pos|C)
P(Pos,-C) = P(C)*P(Pos|-C)

P(Pos) = P(Pos,C)+P(Pos,-C)
```

### Normalization
```
P(C|Pos) = P(Pos,C)/P(Pos)
P(-C|Pos) = P(Pos,-C)/P(Pos)
Where P(C|Pos) + P(-C|Pos) = 1
```

## SVM (Support Vector Machines)

Objective is to maximise the margin between the decision boundary and each of the training samples, in order to maximise the robustness.

### Kernel trick

```
x,y (not linearly separable) => KERNELS => x1,...,xN (linearly separable features) 
None linear separation       <============ Solution
```

## Decision trees

Classifies data by using a tree structure

**Entropy**: Measure of impurity in a bunch of examples. It controls how a DT decides where to split the data. 

`entropy = SUM(-Pi*log(Pi,2)), value between 0 and 1`

**Information gain = entropy(parent) - [weighted average]entropy(children)**

The decision tree algorithm will use the information gain calculation to decide by which feature to do the split and based on which threshold.

## Other algorithms

- **k nearest neighbors (k-NN)**: non-parametric method used for classifications and regression.
- **Adaboost** (aka boosted decision tree)
- **random forest**: averaging multiple deep decision trees, trained on different parts of the same training set, with the goal of reducing the variance. This comes at the cost of increase in the bias and some loss of interpretability, but generally it boots the performance in great measure.

Both Adaboost and random forest are _"ensemble methods"_, which means that are meta classifiers build from usually decision trees.
The goal of ensemble methods is to combine the predictions of several base estimators built with a given learning algorithm in order to improve generalizability/robustness over a single estimator.

There are two families of ensemble methods:
* **Averaging methods**: the main principle is to build several estimators independently and to average their predictions. (e.g. Bagging methods, Forest of randomised trees.)
* **Boosting methods**: estimators are built sequentially and one tries to reduce the bias of the compined estimator. (e.g. AdaBoots, Gradient Tree Boosting)


