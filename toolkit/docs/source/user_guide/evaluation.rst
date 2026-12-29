==========
Evaluation
==========

**ThreeWToolkit** provides a dedicated evaluation workflow for assessing
trained models on unseen data. The workflow separates model training,
prediction, metric calculation, and result visualization.

The general evaluation workflow is:

.. code-block:: text

   Training Data
        |
        v
   Model Training
        |
        v
   Training Results
        |
        +-------------------+
        |                   |
        v                   v
   Validation Data      Test Data
                            |
                            v
                       Predictions
                            |
                            v
                       Assessment
                            |
                            v
                     Metrics & Plots


Training Results
================

After preparing the training and validation datasets, a trainer can be
used to train the model:

.. code-block:: python

   train_results = trainer.train(
       train_dataset=ds_train_transformed,
       val_dataset=ds_val_transformed,
   )

The resulting ``train_results`` object contains the training history,
including the training and validation losses. These values can be used
to analyze the model's learning behavior across epochs.

For example:

.. code-block:: python

   history = train_results.history

   plt.figure(figsize=(10, 5))
   plt.plot(history.val_loss, label="Val Loss")
   plt.plot(history.train_loss, label="Train Loss")
   plt.title("Training and Validation Loss")
   plt.xlabel("Epoch")
   plt.ylabel("Loss")
   plt.legend()


Test Predictions
================

Once the model has been trained, predictions on unseen test data can be
obtained using the same trainer instance:

.. code-block:: python

   test_results = trainer.predict(ds_test_transformed)

The resulting object contains the model predictions and the
corresponding target values, which can then be passed to the assessment
pipeline.


Model Assessment
================

Model performance can be evaluated using ``ModelAssessmentConfig``.
The assessment configuration defines the metrics to be calculated and
provides an evaluation interface for the model predictions.

For example:

.. code-block:: python

   assessment = ModelAssessmentConfig(
       metrics=["accuracy"],
   ).build()

   results = assessment.evaluate(
       training_results=train_results,
       predictions=test_results,
   )

The ``training_results`` argument provides information from the training
process, while ``predictions`` contains the results obtained on the
test set.

Multiple metrics can be specified through the ``metrics`` configuration
according to the requirements of the evaluation task.


Event Detection Metrics (SoftED)
================================

Sample-wise metrics such as accuracy do not tell how far from an event
a detection was. For a detector that has to signal the beginning of an
event, the toolkit provides the SoftED metrics [Salles2024]_, which
give partial credit to detections close to the annotated instant.

A detection at a distance :math:`|t_d - t_e|` from its closest event
scores

.. math::

   \mu = \max\left(1 - \frac{|t_d - t_e|}{k},\; 0\right),

in which :math:`k` is the tolerance, in samples. Each event rewards only
its closest detection, and the others are false positives. The scores
replace the hits in the confusion matrix, from which precision, recall
and F1 are calculated.

SoftED compares instants, while the labels of the 3W Dataset cover all
samples of an event. ``event_onsets`` converts one into the other:

.. code-block:: python

   import numpy as np
   from ThreeWToolkit.metrics import event_onsets, softed_evaluation

   # Normal, transient (101) and steady (1) states of an instance
   labels = np.repeat([0, 101, 1], [300, 200, 500])
   # The detector signals the event 12 samples late
   predicted = np.repeat([0, 1], [312, 688])

   result = softed_evaluation(
       y_true=event_onsets(labels),
       y_pred=event_onsets(predicted, include_initial=True),
       k=60,
   )
   result.f1  # 0.8

With ``include_initial=True``, an alarm that is on from the first sample
counts as a detection.

``softed_precision_score``, ``softed_recall_score`` and
``softed_f1_score`` return each metric directly.

Some points deserve attention:

* **Choice of k.** It should represent how far from the event a
  detection is still useful in operation, and be defined before looking
  at the results. The default, 15 samples, is the value adopted in the
  original paper. The 3W Dataset has one sample per second, so ``k=600``
  is a tolerance of 10 minutes. If the signal is downsampled, ``k``
  must be adjusted.
* **Early detections.** The tolerance is symmetric. A detection before
  the event scores the same as another one equally late.
* **Beginning of the real instances.** In version 2.0.0 of the dataset,
  the first 3600 samples of every real instance have no label. A
  detection there counts as a false positive. Evaluate from the first
  labeled sample on if the detector should not be judged there.
* **Events without a recorded beginning.** All instances of severe
  slugging (3) and flow instability (4) are already in the event when
  the labels start. ``event_onsets`` marks no onset in them, and SoftED
  cannot measure whether their events were detected.
* **Series without events or detections.** The original paper does not
  define the metrics in these cases. The value returned is controlled
  by ``zero_division``, as in scikit-learn.
* **Not available in ModelAssessment.** Assessment receives the
  predictions of many windows without their position in time. SoftED
  has to be calculated for each instance, over its continuous series.

.. [Salles2024] R. Salles, J. Lima, M. Reis, R. Coutinho, E. Pacitti,
   F. Masseglia, R. Akbarinia, C. Chen, J. Garibaldi, F. Porto,
   E. Ogasawara. SoftED: Metrics for soft evaluation of time series
   event detection. *Computers & Industrial Engineering*, 198, 110728,
   2024. https://doi.org/10.1016/j.cie.2024.110728


Assessment Visualization
========================

Evaluation results can also be visualized using
``AssessmentVisualizationConfig``. The visualization component provides
methods for inspecting model predictions and assessment results.

For classification tasks, a confusion matrix can be generated from the
true and predicted labels:

.. code-block:: python

   plotter = AssessmentVisualizationConfig().build()

   fig = plotter.plot_confusion_matrix(
       y_true=test_results.y_true,
       y_pred=test_results.y_pred,
       normalize=True,
       title="Normalized Confusion Matrix",
   )

The ``normalize`` option can be used to display the confusion matrix
using normalized values, making it easier to compare the distribution
of predictions across classes.

Evaluation Workflow
===================

A complete evaluation workflow therefore consists of four main stages:

1. Train the model using training and validation data.
2. Generate predictions for the test dataset.
3. Evaluate the predictions using ``ModelAssessmentConfig``.
4. Visualize the resulting predictions using
   ``AssessmentVisualizationConfig``.

This separation allows the same training and prediction results to be
used by different assessment and visualization components.

For a complete example of model assessment, including the preparation
of the datasets and interpretation of the results, see the
:doc:`../_demos_gen/11_assessment_examples` tutorial.