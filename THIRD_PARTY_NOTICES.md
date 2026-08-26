# Third-party notices

## cruxopen/openISP

- Repository: <https://github.com/cruxopen/openISP>
- Pinned commit: `d4947e1aa5f4af83c3640131dbca8a675b613ec6`
- File studied: `model/cfa.py`
- Use: Malvar-mode CFA interpolation equations

The OpenISP project is not vendored. Its equations are expressed in CUDA and
test-side scalar code with explicit Bayer phase, reflect-101 borders, F32
arithmetic, BGR16 quantization, crop parity, and independent row strides.

No OpenCV CUDA kernel or vendor-confidential material is included.

### openISP license

MIT License

Copyright (c) 2019 cruxopen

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
