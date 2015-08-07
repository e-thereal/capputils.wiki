## 4. Training RBM using tbblas


Here we will introduce two ways based on tbblas in which you could implement RBM(Restricted Boltzmann Machines) training. One is implemented from scratch and the other is done using ``tbblas::deeplearn``, which includes some existed deep learning classes.


### Training from scratch

Before implementing RBM trainer, you need to know some basic ideas and algorithms about RBM. There have been plenty of tutorials on RBM and here we just recommend some for you.

_http://deeplearning.net/tutorial/rbm.html_ basic idea on RBM

_https://www.cs.toronto.edu/~hinton/absps/guideTR.pdf_ a practical guide to training RBM


After reading something related to RBM, it would be easier to follow what we will say below.

In this section, we will train a simple binary RBM on MNIST database. You just need to change loading data function and some training codes if you want to train a more complex version of RBM. In order to leave you with an impression that how simple it would be to implement RBM using tbblas, we first put the whole code for RBM trainer below. The only extra thing you need to do so that this code could be compiled and run smoothly is downloading MNIST database. The address and the code are attached below.

_http://yann.lecun.com/exdb/mnist/_ the MNIST database


```cpp
#include <tbblas/tensor.hpp>
#include <tbblas/linalg.hpp>
#include <tbblas/math.hpp>
#include <tbblas/io.hpp>
#include <tbblas/reshape.hpp>
#include <tbblas/random.hpp>
#include <tbblas/zeros.hpp>
#include <tbblas/repeat.hpp>
#include <fstream>

unsigned flip(unsigned input) {
  return (input & 0xFF) << 24 | (input & 0xFF00) << 8 | (input & 0xFF0000) >> 8 | (input & 0xFF000000) >> 24;
}

template<class T, bool device>
void loaddata(const std::string& datasetname, tbblas::tensor<T, 2, device>& tensor)
{
  using namespace tbblas;

  // Open stream
  std::ifstream in(datasetname.c_str(), std::ios_base::binary);
  assert(in);
  int magic_number, numberofitems, image_row, image_column;
  in.read((char*)&magic_number, sizeof(magic_number));
  assert(flip(magic_number) == 2051);

  // Read number of images and image dimension
  in.read((char*)&numberofitems, sizeof(numberofitems));
  in.read((char*)&image_row, sizeof(image_row));
  in.read((char*)&image_column, sizeof(image_column));

  numberofitems = flip(numberofitems);
  image_row = flip(image_row);
  image_column = flip(image_column);

  // Read data set and write images into the rows of the data matrix
  tensor.resize(seq(numberofitems, image_row * image_column));
  std::vector<unsigned char> buffer(image_row * image_column);
  for (size_t iRow = 0; iRow < numberofitems; ++iRow) {
    in.read((char*)&buffer[0], sizeof(char) * buffer.size());
    thrust::copy(buffer.begin(), buffer.end(), row(tensor, iRow).begin());
  }
}

int main( int argc, char** argv)
{
  using namespace tbblas;

  // Read data from data set(specific for MNIST database)
  tensor<float, 2> D;
  loaddata("train-images-idx3-ubyte", D);

  // Make data binary by setting every value above the average to 1
  D = D > sum(D) / D.count();

  // Initialize some hyper-parameters
  const int sampleCount = D.size()[0], visibleCount = D.size()[1], hiddenCount = 128;
  const int batchSize = 128, epochCount = 100;
  const float learningRate = 0.003, weightDecay = 0.0002, momentum = 0.9;

  // Initialize model (initial weights are sampled from a normal distribution of zero mean and standard deviation of 0.0002
  tbblas::tensor<float, 2, true> W = 0.0002 * random_tensor<float, 2, true, normal<float> >(visibleCount, hiddenCount);
  tbblas::tensor<float, 2, true> b = zeros<float>(1, visibleCount);
  tbblas::tensor<float, 2, true> c = zeros<float>(1, hiddenCount);

  // Variables required for training
  tensor<float, 2, true> V, V2, H, dW = zeros<float>(W.size()), db = zeros<float>(b.size()), dc = zeros<float>(c.size());
  tensor<float, 2, true> prods, visact, hidact;
  random_tensor2<float, 2, true, uniform<float> > randu_v(batchSize, visibleCount), randu_h(batchSize, hiddenCount);

  // Start main train loop
  for(int iEpoch = 0; iEpoch < epochCount; ++iEpoch) {
    float error = 0;
    for (int iSample = 0; iSample + batchSize <= sampleCount; iSample += batchSize) {

      // Fixed momentum
      dW = momentum * dW, db = momentum * db, dc = momentum * dc;

      // Copy current mini-batch to the GPU
      V = D[seq(iSample, 0), seq(batchSize, visibleCount)];

      // Infer hidden units: H = sigm(VW + c)
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));

      // (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW += prods / V.size()[0];
      db += visact / V.size()[0];
      dc += hidact / V.size()[0];

      // Calculate reconstruction error
      V2 = prod(H, trans(W));
      V2 = sigm(V2 + repeat(b, V2.size() / b.size()));
      error += dot(V - V2, V - V2) / V.size()[1];

      // Gibbs sampling
      H = H > randu_h();
      V = prod(H, trans(W));
      V = sigm(V + repeat(b, V.size() / b.size())) > randu_v();

      // Infer hidden units
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));

      // (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW -= prods / V.size()[0];
      db -= visact / V.size()[0];
      dc -= hidact / V.size()[0];

      // Update model
      W += learningRate * (dW - weightDecay * W);
      b += learningRate * db;
      c += learningRate * dc;
    }
    std::cout << "Error at epoch " << iEpoch + 1 << " of " << epochCount << " = " << (sqrt(error / sampleCount)) << std::endl;
  }

  return 0;
}
```


It would be a little bit hard for you to read the code above if it's your first time to use tbblas. But we're pretty sure that you will understand them all and are able to implement your own RBM easily if you follow this whole tutorial carefully.

OK, it's time to separate RBM trainer code into tiny parts and introduce what on earth they're doing now. 


*data loading part*

```cpp
unsigned flip(unsigned input) {
  return (input & 0xFF) << 24 | (input & 0xFF00) << 8 | (input & 0xFF0000) >> 8 | (input & 0xFF000000) >> 24;
}

template<class T, bool device>
void loaddata(const std::string& datasetname, tbblas::tensor<T, 2, device>& tensor)
{
  using namespace tbblas;

  // Open stream
  std::ifstream in(datasetname.c_str(), std::ios_base::binary);
  assert(in);
  int magic_number, numberofitems, image_row, image_column;
  in.read((char*)&magic_number, sizeof(magic_number));
  assert(flip(magic_number) == 2051);

  // Read number of images and image dimension
  in.read((char*)&numberofitems, sizeof(numberofitems));
  in.read((char*)&image_row, sizeof(image_row));
  in.read((char*)&image_column, sizeof(image_column));

  numberofitems = flip(numberofitems);
  image_row = flip(image_row);
  image_column = flip(image_column);

  // Read data set and write images into the rows of the data matrix
  tensor.resize(seq(numberofitems, image_row * image_column));
  std::vector<unsigned char> buffer(image_row * image_column);
  for (size_t iRow = 0; iRow < numberofitems; ++iRow) {
    in.read((char*)&buffer[0], sizeof(char) * buffer.size());
    thrust::copy(buffer.begin(), buffer.end(), row(tensor, iRow).begin());
  }
}
int main( int argc, char** argv)
{
  using namespace tbblas;

  // Read data from data set(specific for MNIST database)
  tensor<float, 2> D;
  loaddata("train-images-idx3-ubyte", D);
```
  
What a long part :). But this part has almost nothing to do with tbblas and you could realize how short the code left is for really training RBM. 

``flip()`` function is for flipping the big endian integer in MNIST to little endian mode in order to get correct integer value in our machine. It integer in your computer is store in big endian, you probably don't need to use this flip function at all.

The only tiny part related to tbblas is where we load vector type data to tensor type for further processing.


```cpp

// Read data set and write images into the rows of the data matrix
tensor.resize(seq(numberofitems, image_row * image_column));
std::vector<unsigned char> buffer(image_row * image_column);
for (size_t iRow = 0; iRow < numberofitems; ++iRow) {
    in.read((char*)&buffer[0], sizeof(char) * buffer.size());
    thrust::copy(buffer.begin(), buffer.end(), row(tensor, iRow).begin());
  }

```

`` tensor.resize() `` function is actually used for allocating the exact amount of memory you specify to this variable so that we could store data in it.

``thrust::copy(buffer.begin(), buffer.end(), row(tensor, iRow).begin())`` allows you to transfer data from vector to tensor. The reason we do that instead of transfering whole data into tensor in this example is because the default storing order in tensor type is column-major order, so in order to transfer in row-major order, we could do that instead. (PS:There are also some other ways to achieve this goal)

*data training part*

```cpp
// Make data binary by setting every value above the average to 1
  D = D > sum(D) / D.count();

  // Initialize some hyper-parameters
  const int sampleCount = D.size()[0], visibleCount = D.size()[1], hiddenCount = 128;
  const int batchSize = 128, epochCount = 100;
  const float learningRate = 0.003, weightDecay = 0.0002, momentum = 0.9;

  // Initialize model (initial weights are sampled from a normal distribution of zero mean and standard deviation of 0.0002
  tbblas::tensor<float, 2, true> W = 0.0002 * random_tensor<float, 2, true, normal<float> >(visibleCount, hiddenCount);
  tbblas::tensor<float, 2, true> b = zeros<float>(1, visibleCount);
  tbblas::tensor<float, 2, true> c = zeros<float>(1, hiddenCount);

  // Variables required for training
  tensor<float, 2, true> V, V2, H, dW = zeros<float>(W.size()), db = zeros<float>(b.size()), dc = zeros<float>(c.size());
  tensor<float, 2, true> prods, visact, hidact;
  random_tensor2<float, 2, true, uniform<float> > randu_v(batchSize, visibleCount), randu_h(batchSize, hiddenCount);

  // Start main train loop
  for(int iEpoch = 0; iEpoch < epochCount; ++iEpoch) {
    float error = 0;
    for (int iSample = 0; iSample + batchSize <= sampleCount; iSample += batchSize) {

      // Fixed momentum
      dW = momentum * dW, db = momentum * db, dc = momentum * dc;

      // Copy current mini-batch to the GPU
      V = D[seq(iSample, 0), seq(batchSize, visibleCount)];

      // Infer hidden units: H = sigm(VW + c)
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));

      // (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW += prods / V.size()[0];
      db += visact / V.size()[0];
      dc += hidact / V.size()[0];

      // Calculate reconstruction error
      V2 = prod(H, trans(W));
      V2 = sigm(V2 + repeat(b, V2.size() / b.size()));
      error += dot(V - V2, V - V2) / V.size()[1];

      // Gibbs sampling
      H = H > randu_h();
      V = prod(H, trans(W));
      V = sigm(V + repeat(b, V.size() / b.size())) > randu_v();

      // Infer hidden units
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));

      // (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW -= prods / V.size()[0];
      db -= visact / V.size()[0];
      dc -= hidact / V.size()[0];

      // Update model
      W += learningRate * (dW - weightDecay * W);
      b += learningRate * db;
      c += learningRate * dc;
    }
    std::cout << "Error at epoch " << iEpoch + 1 << " of " << epochCount << " = " << (sqrt(error / sampleCount)) << std::endl;
  }

  return 0;
}
```

```cpp
// Make data binary by setting every value above the average to 1
  D = D > sum(D) / D.count();
```
Because what we are going to train is binary version RBM, which means that both visible units and hidden units are binary type (0 or 1),  we need to binarize the data first so that we could assign it to visible units. The code above is for this purpose. What the code does is that pixels that have higher intensity than average one are assigned to 1 and pixels whose intensity are lower than average are assigned to 0. 

```cpp
for(int iEpoch = 0; iEpoch < epochCount; ++iEpoch) {
   float error = 0;
   for (int iSample = 0; iSample + batchSize <= sampleCount; iSample += batchSize) {
```

This part is the main loop for training RBM. The outer loop means how many times we'll swipe all the data and inner loop stands for how many loops we need to swipe the whole database once. ``batchSize``stands for the number of data we use to update the performance of RBM once and ``sampleCount`` is the number of pictures in database (now every picture has been reshaped into a row of tensor).

```cpp
// Fixed momentum
     dW = momentum * dW, db = momentum * db, dc = momentum * dc;
```
This part is used for accelerating the learning speed when confronting a long gentle slope and for avoiding stucking in some local maximum.

```cpp
// Copy current mini-batch to the GPU
      V = D[seq(iSample, 0), seq(batchSize, visibleCount)];

      // Infer hidden units: H = sigm(VW + c)
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));
```
The part above is for reading some data into GPU memory and infer hidden units based on visible units.

```cpp
// (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW += prods / V.size()[0];
      db += visact / V.size()[0];
      dc += hidact / V.size()[0];
```
The part above is for calculating positive part gradient

```cpp
// Calculate reconstruction error
      V2 = prod(H, trans(W));
      V2 = sigm(V2 + repeat(b, V2.size() / b.size()));
      error += dot(V - V2, V - V2) / V.size()[1];
```
The part above is for calculating the reconstruction error in order to roughly measure the performance of RBM. The reconstruction error can help you adjust parameters like learning rate, momentum and so on. In general, the less error RBM has, the better it is, but it's not always the case. Sometimes, low reconstruction error after too many epochs can probably suggest overfitting problem.

```cpp
// Gibbs sampling
      H = H > randu_h();
      V = prod(H, trans(W));
      V = sigm(V + repeat(b, V.size() / b.size())) > randu_v();

     // Infer hidden units
      H = prod(V, W);
      H = sigm(H + repeat(c, H.size() / c.size()));
```
In order to get the negative gradient part, theoratically we need to iterate the above operations infinite times. But practically in most cases, only one more Gibbs sampling operation is enough for getting the approximation of model distribution and this method is called CD-1(Contrasive Divergence-1).

```cpp
// (x_n)(mu_n)'
      prods = prod(trans(V), H);

      // Calculate the total activation of the hidden and visible units
      visact = sum(V, 0);
      hidact = sum(H, 0);

      // Update the gradient
      dW -= prods / V.size()[0];
      db -= visact / V.size()[0];
      dc -= hidact / V.size()[0];

      // Update model
      W += learningRate * (dW - weightDecay * W);
      b += learningRate * db;
      c += learningRate * dc;
```
The part above is for calculating the negative gradient part and updating weight matrix, visible units bias and hidden units bias. You could also see that we use weightdecay method with purpose of reducing overfitting, making hidden units smoother and more interpretable, "unsticking" hidden units and improving the mixing rate of the alternating Gibbs Markov chain.


Now, we have succeeded in implementing RBM trainer from scratch. 

### Training using tbblas::deeplearn classes

For now, the tbblas RBM class is still rather low level, so there is no "take my data and do what ever you want" function, but it has provided you with some basic operation function that you will need, like inferring hidden units, sampling hidden units, inferring visible units and so on, which for sure can save you a lot of time because you don't need to consider all the details included in implementing the code. 

Let's first have a look at the code.

```cpp
/* Skip the part for getting data into D...*/

// Calculating mean and stddev of dataset
float data_mean, data_std;
data_mean = sum(D) / D.count();
data_std = sqrt(dot((D - data_mean), (D - data_mean)) / D.count());
std::cout << "data mean: " << data_mean << " data_std: " << data_std;

// gaussian units
D = (D - data_mean) / data_std;

tbblas::tensor<float, 2> mean(1,visibleCount), stddev(1,visibleCount);
mean = data_mean * ones<float>(1, visibleCount);
stddev = data_std * ones<float>(1,visibleCount);


rbm_model<float> RBM_model;

tbblas::tensor<float, 2> m = ones<float>(1, visibleCount);
tbblas::tensor<float, 2> b = zeros<float>(1, visibleCount);
tbblas::tensor<float, 2> c = zeros<float>(1, hiddenCount);
tbblas::tensor<float, 2> W = standardDeviation * random_tensor<float, 2, false, normal<float> >(visibleCount, hiddenCount);

RBM_model.set_weights(W);
RBM_model.set_visible_bias(b);
RBM_model.set_hidden_bias(c);
RBM_model.set_mask(m);

RBM_model.set_visibles_type(unit_type::Gaussian);
RBM_model.set_hiddens_type(unit_type::Bernoulli);

RBM_model.set_mean(mean);
RBM_model.set_stddev(stddev);


// Start main train loop
for(int iEpoch = 0; iEpoch < epochCount; ++iEpoch) {

error = 0;
learningDecay = (float)getLearningDecay() / ((float)getLearningDecay() + (float)iEpoch);

for (int iSample = 0; iSample + batchSize <= sampleCount; iSample += batchSize) {

  V2 = V = D[seq(iSample, 0), seq(batchSize, visibleCount)];
  RBM.visibles() = V;
  RBM.init_dropout(dropout_rate);
  RBM.infer_hiddens();

  H = RBM.hiddens();
  s = sum(H) / H.count();
  if(iSample == 0) {
    std::cout << "Hidden units average value" << s;
  }

  RBM.update_positive_gradient();

  RBM.sample_hiddens();
  RBM.sample_visibles();

  RBM.infer_hiddens();
  RBM.update_negative_gradient();

  RBM.momentum_step(epsilonw * learningDecay, momentum, weightDecay);

  error += sqrt(dot(RBM.visibles() - V2, RBM.visibles() - V2) / RBM.visibles().count());
}

std::cout << "Error at epoch " << iEpoch + 1 << " of " << epochCount << " = " << error / batchSize;
}
```

In this implementation, the deeplearn classes you need are ``rbm_model<T>`` and ``rbm<T>``. ``rbm_model<T>`` is for setting some parameters, such as weights, visible bias, hidden bias, visible units type, hidden units type and so on. There are plenty of methods for you set these parameters, which you can see from the code above. After that, let's move on directly to the training part of RBM, where the main differences exist compared with implementation of RBM using basic tbblas operations.

```cpp
// Start main train loop
for(int iEpoch = 0; iEpoch < epochCount; ++iEpoch) {

error = 0;
learningDecay = (float)getLearningDecay() / ((float)getLearningDecay() + (float)iEpoch);

for (int iSample = 0; iSample + batchSize <= sampleCount; iSample += batchSize) {

  V2 = V = D[seq(iSample, 0), seq(batchSize, visibleCount)];

  RBM.visibles() = V;
  RBM.init_dropout(dropout_rate);
  RBM.infer_hiddens();

  H = RBM.hiddens();
  s = sum(H) / H.count();
  if(iSample == 0) {
    std::cout << "Hidden units average value" << s;
  }

  RBM.update_positive_gradient();

  RBM.sample_hiddens();
  RBM.sample_visibles();
  RBM.infer_hiddens();

  RBM.update_negative_gradient();
  RBM.momentum_step(epsilonw * learningDecay, momentum, weightDecay);

  error += sqrt(dot(RBM.visibles() - V2, RBM.visibles() - V2) / RBM.visibles().count());
}

std::cout << "Error at epoch " << iEpoch + 1 << " of " << epochCount << " = " << error / batchSize;
}
```
You probably find that there's some small differences between these two RBM trainers above. That's correct because here we use Gaussian type visible units and also add learning rate decay and drop out. Feel free to check these techniques online.

The way you can transfer your data into visible units of rbm class is ``RBM.visibles() = V;``. This is validate because the return type of rbm::visibles() is a reference to its protected variable, V. The other methods do exactly what their names are, such as ``infer_hiddens()`` and ``update_positive_gradient()``. The final update method is called ``rbm::momentum_step(...) ``. Actually it also has a different final updating method called `` rbm::adadelta_step(...) `` which uses different updating tricks. The detailed implementation of these methods can be found in tbblas/deeplearn/rbm.hpp, which can help you figure them out better.


In the end, if you have successfully implemented RBM but don't have a good performance, that's probably the parameter problem. The training guide that we mentioned above written by Geoffrey Hinton introduces a lot of practice-oriented guidance and will probably help you out. Finally, wish you good luck in using tbblas.