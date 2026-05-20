### Start Up

First look into the `dataset_explore.ipynb` and get familiar with the data.

### Codes need your implementation

1. `op.py` 
   Implement the forward and backward function of `class Linear`
   Implement the `MultiCrossEntropyLoss`. Note that the `Softmax` layer could be included in the `MultiCrossEntropyLoss`.
   Try to implement `conv2D`, do not worry about the efficiency.
   You're welcome to implement other complicated layer (e.g.  ResNet Block or Bottleneck)
2. `models.py` You may freely edit or write your own model structure.
3. `mynn/lr_scheduler.py` You may implement different learning rate scheduler in it.
4. `MomentGD` in `optimizer.py`
5. Modifications in `runner.py` if needed when your model structure is slightly different from the given example.


### Train the model.

Open test_train.py, modify parameters and run it.

If you want to train the model on your own dataset, just change the values of variable *train_images_path* and *train_labels_path*

### Test the model.

Open test_model.py, specify the saved model's path and the test dataset's path, then run the script, the script will output the accuracy on the test dataset.



### Updated experiment entrypoints (Project-1 aligned)

1. Part A / Part B training (MLP or CNN):
   - `python test_train.py --model mlp --optimizer sgd --scheduler multistep --epochs 5`
   - `python test_train.py --model cnn --optimizer sgd --scheduler multistep --epochs 5`

2. Optional Direction 1 (Optimization):
   - `python test_train.py --model mlp --optimizer momentum --scheduler multistep --lr 0.03 --epochs 5`
   - `python test_train.py --model cnn --optimizer momentum --scheduler exp --lr 0.01 --epochs 5`

3. Test set evaluation:
   - `python test_model.py --model mlp --model-path ./best_models/mlp_sgd_multistep/best_model.pickle --save-confusion`
   - `python test_model.py --model cnn --model-path ./best_models/cnn_sgd_multistep/best_model.pickle --save-confusion`

4. Optional Direction 4/5 analysis scripts:
   - Robustness analysis:
     - `python robustness_analysis.py --model cnn --model-path ./best_models/cnn_sgd_multistep/best_model.pickle`
   - Error analysis and visualization:
     - `python error_analysis.py --model cnn --model-path ./best_models/cnn_sgd_multistep/best_model.pickle`
