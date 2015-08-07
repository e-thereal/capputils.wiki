# Introduction

The tbblas library provides the multidimenional datatype tensor, which is defined in the header file ``tbblas/tensor.hpp``. In this tutorial, you will learn how to create tensors and how to do some basic operations on them. This tutorial follows mainly the Octave introduction from Andrew Ng's machine learning course on coursera.

## 1. Basic Operations

Let's start with matrices and some simple operations. In tbblas, a matrix is a two-dimensional tensor. The following code defines a 3x2 matrix A, initializes the matrix with some values and shows the values on the command line.

```cpp
#include <tbblas/tensor.hpp>
#include <tbblas/io.hpp>

int main() {
  using namespace tbblas;

  typedef tbblas::tensor<float, 2> matrix_t;
  matrix_t A(3, 2);
  A = 1, 2,
      3, 4,
      5, 6;
  tbblas_print(A);

  return 0;
}
```
You can set the values of a matrix directly using the comma notation. However, tbblas can not deduce the dimension of the matrix from this notation. Therefore, it is important to specify the size of the matrix before filling the matrix with values using the comma notation. You can then print the values of the matrix to standard output using tbblas_print(). The previous code produces the following output:
```
A = [3x2]
  1        2
  3        4
  5        6
```

Similarly, you can create vectors. To be able to differentiate between row and column vectors, vectors are treated as 2D matrices in tbblas. The following code creates a 1x3 row vector containing the values 1 to 3.
```cpp
matrix_t v(1,3);
v = 1, 2, 3;
tbblas_print(v);
```
Output:
```
v = [1x3]
  1    2    3
```

You create a column vector by specifying the according dimension during the initialization of the vector.
```cpp
matrix_t v(3,1);
v = 1, 2, 3;
tbblas_print(v);
```
Output:
```
v = [3x1]
  1
  2
  3
```
Here is another way to initialize a matrix. It creates a 2x3 matrix that is the matrix of all ones and zeros() works the same way as ones() except that all elements in matrix are zero.
```cpp
#include <tbblas/tensor.hpp>
#include <tbblas/ones.hpp>
#include <tbblas/io.hpp>

int main() {
  using namespace tbblas;
  typedef tensor<float, 2> matrix_t;
  matrix_t A = ones<float>(2,3);
  tbblas_print(A);
  return 0;
}
```
The `` <float> `` beside `` ones `` is actually specifying the type of a single element.

Output:
```
A = [2x3]
  1  1  1
  1  1  1
```
Likewise, we can create a 2x3 matrix with all twos as follows
```cpp
matrix_t C = 2 * ones(2, 3);
tbblas_print(C);
```
Output:
```
C = [2x3]
  2  2  2
  2  2  2
```
There's a way to get a random matrix as well.
```cpp
#include <tbblas/tensor.hpp>
#include <tbblas/io.hpp>
#include <tbblas/random.hpp>
int main() {
  using namespace tbblas;
  typedef random_tensor2<float, 2, false, uniform<float> > urand_t;
  typedef random_tensor2<float, 2, false, normal<float> > nrand_t;
  typedef tensor<float, 2, false> matrix_t;

  urand_t U(1,3);
  tbblas_print(U());
  nrand_t N(2,3);
  tbblas_print(N());

  return 0;
}
```
Output:
```
U() = [1 x 3]
    0.67479    0.075401      0.9957 

N() = [2 x 3]
    -0.8756      0.8603  -0.0030155 
   -0.14155     -2.1047   -0.092812 
```
Actually, random matrix U and N use different random distributions, which are uniform distribution and normal distribution. Every element in a random matrix is assigned value independently according to specific distribution. In tbblas, uniform distribution is designed to take value randomly from 0 to 1 with the same probability and normal distribution takes 0 as mean value and 1 as standard deviation.


It is also possible to get another set of random values in the same matrix. But do remember that every time when you restart the executable file, the random result that we get will be the same as before. So it's not possible if you want to get a new random matrix by restarting the executable file.
```cpp
tbblas_print(U());
tbblas_print(U()); 
```
Output:
```
U() = [1 x 3]
    0.67479    0.075401      0.9957 

U() = [1 x 3]
    0.41546     0.11232     0.69821 
```
In addition, if you want to get the same value as the last random matrix, you just need to pass a bool parameter with the value of false into it.
```cpp
tbblas_print(U());
tbblas_print(U(false)); 
```
Output:
```
U() = [1 x 3]
    0.67479    0.075401      0.9957 

U(false) = [1 x 3]
    0.67479    0.075401      0.9957 
```
you can also assign the random matrix to an ordinary matrix.
```cpp
matrix_t A = U();
tbblas_print(A);
```
In this way of initializing, the size of A will be automatically changed to the size of U.

Output:
```
A = [1 x 3]
    0.67479    0.075401      0.9957 
```
We could also get an identity matrix.
```cpp
#include <tbblas/identity.hpp>
...
matrix_t A(5,5);
A = identity<float>(5);
tbblas_print(A);
...
```
Output:
```
A = [5 x 5]
          1           0           0           0           0 
          0           1           0           0           0 
          0           0           1           0           0 
          0           0           0           1           0 
          0           0           0           0           1 
```
Let's build a matrix A, with dimension 2 x 3. We can return its size using `` size() `` and it actually introduces another type`` sequence<T,dim> `` for storing 1-D vector.
```cpp
#include <tbblas/sequence.hpp>
...
typedef sequence<int, 2> dim_t;
...
matrix_t A(2,3);
dim_t size = A.size();
tbblas_print(size);
...
```
Output:
```
size = 2 3
```
## 2. Moving Data Around

In tbblas, there's a way to load and store data in binary format, which is available to tensor type. You should notice that `` matrix_t `` is just a two-dimensional case of tensor.
```cpp
#include <tbblas/serialize.hpp>
...
A = 1,2,3,
    4,5,6;
std::string filename = "I am a file";
serialize(A, filename); //Write data into a binary file
matrix_t B;
deserialize(filename, B); //Read data from a binary file
tbblas_print(B);
```
You could see that B is automatically resized to the size of A.

Output:
```
B = [2 x 3]
          1           2           3 
          4           5           6 
```
You can access part of elements of matrix using square brackets with index inside.
```cpp
tbblas_print(A[seq(0,0), seq(2,2)]);
```
The first element in square bracket is the start position of elements that you want to take, and the second one is the size of matrix you want. In addition, `` seq ``is actually a way to creat a`` sequence<int,dim> ``object.

Output:
```
A[seq(0,0), seq(2,2)] = [2 x 2]
          1           2 
          4           5 
```
There are also some simple ways to extract the whole row or column from orginal matrix.
```cpp
#include <tbblas/row.hpp>
#include <tbblas/column.hpp>
...
tbblas_print(row(A,0));
matrix_t B;
B = column(A,0);
tbblas_print(B);
...
```
The second parameter of`` row() ``or`` column() ``is the index number of the row or column you want to extract.

Output:
```
row(A,0) = [1 x 3]
          1           2           3 

B = [2 x 1]
          1 
          4 
```
You can even assign value to part of the matrix.
```cpp
matrix_t A(2,3);
A = 1,2,3,
    4,5,6;
matrix_t B(3,3);
B = ones<float>(3,3);

row(B,2) = 2,3,4;
B[seq(0,0), seq(1,3)] = row(A, 0);
tbblas_print(B);
```
Output:
```
B = [3 x 3]
          1           2           3 
          1           1           1 
          2           3           4 
```
## 3. Computing Data

Now you know how to load and save data in tbblas, put your data into matrices, etc. In this section, we'll introduce how to do computational operations on data.


Matrix multiplication and element-wise multiplication are all available for matrices.`` prod() ``is for matrix multiplication and`` * ``is for element-wise multiplication.
```cpp
#include <tbblas/tensor.hpp>
#include <tbblas/io.hpp>
#include <tbblas/ones.hpp>
#include <tbblas/prod.hpp>
int main() {
  using namespace tbblas;

  typedef tbblas::tensor<float, 2, true> gmatrix_t;
  gmatrix_t A(2, 3);
  A = 1,2,3,
      4,5,6;
  gmatrix_t B = ones<float>(3,1);

  gmatrix_t C = prod(A, B);
  tbblas_print(C);

  B = 2 * ones<float>(2,3);
  C = A * B;
  tbblas_print(C);

  return 0;
}
```
For now, tbblas only supports GPU mode matrix to do`` prod() ``. The variable which decides on whether a matrix is stored in GPU or CPU is the third parameter in tensor, the bool parameter. True stands for GPU mode and false or no third parameter stands for CPU mode.

Output:
```
C = [2 x 1]
          6 
         15 

C = [2 x 3]
          2           4           6 
          8          10          12 
```
There are some other element-wise operations as well. Like`` / ``,`` abs() `` for getting absolute value,`` exp() `` for getting the base _e_ exponentiation of these elements,`` log() `` for logarithm and so on.


Let's take`` / `` and `` abs() ``for instance.
```cpp
#include <tbblas/math.hpp>
...
matrix_t A(2,3);
A = -1,-2,-3,
    4, 5, 6;
matrix_t B = 2 * ones<float>(2,3);
matrix_t C = A / B;
tbblas_print(C);

C = abs(A);
tbblas_print(C);
...
```
Output:
```
C = [2 x 3]
       -0.5          -1        -1.5 
          2         2.5           3 

C = [2 x 3]
          1           2           3 
          4           5           6 
```
There are also some operations such as scalar addition and transposition`` trans() ``.
```cpp
#include <tbblas/trans.hpp>
#include <tbblas/arithmetic.hpp>
...
matrix_t C;
C = A + 1;
tbblas_print(C);

matrix_t D = trans(C);
tbblas_print(D);
```

Operations `` max() `` and `` min() ``have the same parameter list, with the only difference that one is for maximum value and one is for minimum value. 

```cpp
#include <tbblas/max.hpp>
#include <tbblas/min.hpp>
...
matrix_t A(2,3);
A = -1,-2,-3,
     4, 5, 6;
matrix_t B(2,3);
B = 1, 2, 3,
    3, 4, 5;
	
matrix_t C = max(A, B);
float D = max(A);
matrix_t E = max(A, 0);
tbblas_print(C);
tbblas_print(D);
tbblas_print(E);
std::cout << "=========================\n";	
C = min(A, B);
D = min(A);
E = min(A, 0);
tbblas_print(C);
tbblas_print(D);
tbblas_print(E);
...
```
Output:
```
C = [2 x 3]
          1           2           3 
          4           5           6 

D = 6
E = [2 x 3]
          0           0           0 
          4           5           6 

=========================
C = [2 x 3]
         -1          -2          -3 
          3           4           5 

D = -3
E = [2 x 3]
         -1          -2          -3 
          0           0           0 


```
In tbblas, you could also do element-wise logical operations like `` == ``, `` > ``, `` < ``, `` > = ``,`` <= ``, `` != `` and so on. Both sides of these operators can be matrix or scalar.
```cpp
#include <tbblas/comparisions.hpp>
...
matrix_t A(2,3);
A = -3,-2,-1,
     4, 5, 6;
matrix_t B(2,3);
B = 1, 2, 3,
    3, 4, 5;

matrix_t C = A > B;
matrix_t D = A <= -1;
matrix_t E = 4 == A;
matrix_t F = A != 4;

tbblas_print(C);
tbblas_print(D);
tbblas_print(E);
tbblas_print(F);
...
```
Output:
```
C = [2 x 3]
          0           0           0 
          1           1           1 

D = [2 x 3]
          1           1           1 
          0           0           0 

E = [2 x 3]
          0           0           0 
          1           0           0 

F = [2 x 3]
          1           1           1 
          0           1           1 
```
Operations`` sum() ``can be used for adding all elements of a matrix all adding all elements along one specific dimension. `` floor() `` is used for rounding value downwards to the nearest integer.(This name is actually a little bit confusing)

```cpp
#include <tbblas/sum.hpp>
#include <tbblas/math.hpp>
#include <tbblas/arithmetic.hpp>
...
matrix_t A(2,3);
A = -3,-2,-1,
     4, 5, 6;

float C = sum(A);
matrix_t D = sum(A, 0);
matrix_t E = sum(A, 1);
matrix_t F = floor(A + 0.1f);

tbblas_print(C);
tbblas_print(D);
tbblas_print(E);
tbblas_print(F);
```
You could see that`` sum(A,0) ``is suming all elements along column and`` sum(A, 1) `` is along row.

Output:
```
C = 9
D = [1 x 3]
          1           3           5 

E = [2 x 1]
         -6 
         15 

F = [2 x 3]
         -3          -2          -1 
          4           5           6 
```
There're also some ways to flip the whole matrix or flip only its specific dimension.
```cpp
#include <tbblas/flip.hpp>
#include <tbblas/row.hpp>
...
matrix_t C = flip(A);
matrix_t D = flip(row(A,1));
matrix_t E = flip(A,0); //only flip the 1st dimension
matrix_t F = flip(row(A,1),1); //only flip the 2nd dimension

tbblas_print(C);
tbblas_print(D);
tbblas_print(E);
tbblas_print(F);
...
```
Output:
```
C = [2 x 3]
          6           5           4 
         -1          -2          -3 

D = [1 x 3]
          6           5           4 

E = [2 x 3]
          4           5           6 
         -3          -2          -1 

F = [1 x 3]
          6           5           4 
```
There are many other operations in tbblas and it would be too long for an introduction if we introduce all of them. The rest of them are left for you to discover and learn on your own in the sampling code and function list.


In tbblas, the most important concepts are Expression, Proxy, Operation and Tensor. There are also other types like sequence and complex which are used for some particular uses. Among the four concepts, tensor is the only one for which data memory is allocated. Expression, Proxy and Operation can be considered as some definitions on how to operate on Tensor. Only if a concept is assigned to a tensor, new memory will be allocated for it. In the function list, there are some detailed instructions on which concept can be used in which function. 


