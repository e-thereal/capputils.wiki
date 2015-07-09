# Introduction

This is going to be the starting point of the tbblas documentation. So far, I'm thinking about a small general tutorial, a list of supported functions and operators and maybe some general note behind the concepts of tbblas. The next step will be to have some deep learning related things.

Let's see if we can add some example code here:

    typedef tbblas::tensor<float, 2> matrix_t;
    matrix_t A = zeros<float>(3, 3), B = ones<float>(3,3), C;
    C = A + B;
    tbblas_print(C);

Let's see how that looks like.