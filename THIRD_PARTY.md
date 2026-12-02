# Third-party code

| File(s) | Author / source | Licence | Notes |
|---|---|---|---|
| `matlab/BayesianNNCP_Gibbs.m`, `matlab/Probability_draw.m`, `matlab/lyRMSE.m`, `matlab/ktensor_r.m` | Zecan Yang, [zecanyang/BNTC](https://github.com/zecanyang/BNTC) | MIT, Copyright (c) 2024 Zecan Yang (licence text below) | `BayesianNNCP_Gibbs.m` modified: stores the burn-in and stopping iterations (`burnin_used`, `final_iter_used`); sampling unchanged. |
| `matlab/khatrirao_fast.m` | MATLAB Tensor Toolbox, Sandia Corporation | BSD 2-Clause (Tensor Toolbox licence) | Header kept as distributed. |
| `rtnorm.m` (**not included**) | Vincent Mazet, CNRS / Université de Strasbourg | GPL-2.0-or-later | Called by `Probability_draw.m`. Download `rtnorm.m` (MATLAB version) from <https://github.com/vincmazet/rtnorm> or MATLAB File Exchange and place it in `matlab/`. |

All other files were written for this project and are under the MIT licence in `LICENSE`.

## MIT licence of zecanyang/BNTC

```
Copyright (c) 2024 Zecan Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
