#pragma once
#include "Imagelib.h"
#include "CTensor.h"
#include <omp.h>

#define MEAN_INIT 0
#define LOAD_INIT 1

// Layer는 tensor를 입/출력으로 가지며, 특정 operation을 수행하는 Convolutional Neural Netowork의 기본 연산 단위


class Layer {
protected:
	int fK; // kernel size in K*K kernel
	int fC_in; // number of channels
	int fC_out; //number of filters
	string name;
public:
	Layer(string _name, int _fK, int _fC_in, int _fC_out) : name(_name), fK(_fK), fC_in(_fC_in), fC_out(_fC_out) {}
	virtual ~Layer() {}; //가상소멸자 (참고: https://wonjayk.tistory.com/243)
	virtual Tensor3D* forward(const Tensor3D* input) = 0;
	//	virtual bool backward() = 0;
	virtual void print() const = 0;
	virtual void get_info(string& _name, int& _fK, int& _fC_in, int& _fC_out) const = 0;
};


class Layer_ReLU : public Layer {
public:
	Layer_ReLU(string _name, int _fK, int _fC_in, int _fC_out) : Layer(_name, _fK, _fC_in, _fC_out) {}
	~Layer_ReLU() {}
	Tensor3D* forward(const Tensor3D* input) override {
		// (구현할 것)
		// 동작1: input tensor에 대해 각 element x가 양수이면 그대로 전달, 음수이면 0으로 output tensor에 전달할것    
		// 동작2: 이때, output tensor는 동적할당하여 주소값을 반환할 것
		// 함수1: Tensor3D의 맴버함수인 get_info(), get_elem(), set_elem()을 적절히 활용할 것

		int nH, nW, nC;
		input->get_info(nH, nW, nC);
		Tensor3D* output = new Tensor3D(nH, nW, nC);

		for (int h = 0; h < nH; h++) {
			for (int w = 0; w < nW; w++) {
				for (int c = 0; c < nC; c++) {
					double val = input->get_elem(h, w, c);
					if (val < 0) val = 0;
					output->set_elem(h, w, c, val);
				}
			}
		}
		
		cout << name << " is finished" << endl;
		return output;
	};
	void get_info(string& _name, int& _fK, int& _fC_in, int& _fC_out) const override {
		// (구현할 것)
		// 동작: Tensor3D의 get_info()와 마찬가지로 맴버 변수들을 pass by reference로 외부에 전달
		_name = name; _fK = fK; _fC_in = fC_in; _fC_out = fC_out;
	}
	void print() const override {
		// (구현할 것)
		// 동작: Tensor3D의 print()와 마찬가지로 차원의 크기를 화면에 출력
		printf("Layer_ReLU: [%d * %d * %d]\n", fK, fC_in, fC_out);
	}
};



class Layer_Conv : public Layer {
private:
	string filename_weight;
	string filename_bias;
	double**** weight_tensor; // fK x fK x _fC_in x _fC_out 크기를 가지는 4차원 배열
	double*  bias_tensor;     // _fC_out 크기를 가지는 1차원 배열 (bias는 각 filter당 1개 존재) 
public:
	Layer_Conv(string _name, int _fK, int _fC_in, int _fC_out, int init_type, string _filename_weight = "", string _filename_bias = "")
		: Layer(_name, _fK, _fC_in, _fC_out),
		  filename_weight(_filename_weight),
		  filename_bias(_filename_bias)
	{
		// (구현할 것)
		// 동작1: initialization list와 base class의 생성자를 이용하여 맴버 변수를 초기화 할 것
		// 동작2: filename_weight와 filename_bias는 LOAD_INIT 모드일 경우 해당 파일로부터 가중치/바이어스를 불러옴
		// 동작3: init() 함수는 init_type를 입력으로 받아 가중치를 초기화 함 
		// 함수1: dmatrix4D()와 dmatrix1D()를 사용하여 1차원, 4차원 배열을 동적 할당할 것
		
		weight_tensor = dmatrix4D(fK, fK, fC_in, fC_out);
		bias_tensor = dmatrix1D(fC_out);

		init(init_type);
	}
	void init(int init_type) {
		// (구현할 것)
		// 동작1: init_type (MEAN_INIT 또는 LOAD_INIT)에 따라 가중치를 다른 방식으로 초기화 함
		// 동작2: MEAN_INIT의 경우 필터는 평균값을 산출하는 필터가 됨 (즉, 모든 가중치 값이 필터의 크기(fK*fK*fC_in)의 역수와 같아짐 (이때 bias는 모두 0으로 설정)
		// 동작3: LOAD_INIT의 경우 filename_weight, filename_bias의 이름을 가지는 파일의 값을 읽어 가중치에 저장(초기화) 함  
		// 함수1: dmatrix4D()와 dmatrix1D()를 사용하여 1차원, 4차원 배열을 동적 할당할 것
		if (init_type == MEAN_INIT) {
			const double val = 1.0 / static_cast<double>(fK * fK * max(1, fC_in));
			for (int ky = 0; ky < fK; ++ky)
				for (int kx = 0; kx < fK; ++kx)
					for (int ci = 0; ci < fC_in; ++ci)
						for (int co = 0; co < fC_out; ++co)
							weight_tensor[ky][kx][ci][co] = val;
			for (int co = 0; co < fC_out; ++co) bias_tensor[co] = 0.0;
		}
		else if (init_type == LOAD_INIT) {
			// weights
			ifstream fin_w(filename_weight);
			if (!fin_w) {
				cerr << "[WARN] Cannot open weight file: " << filename_weight
					<< " — initializing as zeros.\n";
				for (int ky = 0; ky < fK; ++ky)
					for (int kx = 0; kx < fK; ++kx)
						for (int ci = 0; ci < fC_in; ++ci)
							for (int co = 0; co < fC_out; ++co)
								weight_tensor[ky][kx][ci][co] = 0.0;
			} else {
				// Read in order: co, ci, ky, kx
				for (int co = 0; co < fC_out; ++co)
					for (int ci = 0; ci < fC_in; ++ci)
						for (int ky = 0; ky < fK; ++ky)
							for (int kx = 0; kx < fK; ++kx)
								fin_w >> weight_tensor[ky][kx][ci][co];
				fin_w.close();
			}
			// biases
			ifstream fin_b(filename_bias);
			if (!fin_b) {
				cerr << "[WARN] Cannot open bias file: " << filename_bias
					<< " — initializing as zeros.\n";
				for (int co = 0; co < fC_out; ++co) bias_tensor[co] = 0.0;
			} else {
				for (int co = 0; co < fC_out; ++co) fin_b >> bias_tensor[co];
				fin_b.close();
			}
		}
		else {
			// fallback: zeros
			// print warning
			cerr << "[WARN] Unknown initialization type: " << init_type
				<< " — initializing as zeros.\n";
			for (int ky = 0; ky < fK; ++ky)
				for (int kx = 0; kx < fK; ++kx)
					for (int ci = 0; ci < fC_in; ++ci)
						for (int co = 0; co < fC_out; ++co)
							weight_tensor[ky][kx][ci][co] = 0.0;
			for (int co = 0; co < fC_out; ++co) bias_tensor[co] = 0.0;
		}
	}
	~Layer_Conv() override {
		// (구현할 것)
		// 동작1: weight_tensor와 bias_tensor를 동적 할당 해제할 것
		// 함수1: free_dmatrix4D(), free_dmatrix1D() 함수를 사용
		if (weight_tensor) free_dmatrix4D(weight_tensor, fK, fK, fC_in, fC_out);
		if (bias_tensor) free_dmatrix1D(bias_tensor, fC_out);
		weight_tensor = nullptr;
		bias_tensor = nullptr;
	}
	Tensor3D* forward(const Tensor3D* input) override {
		// (구현할 것)
		// 동작1: 컨볼루션 (각 위치마다 y = WX + b)를 수행
		// 동작2: output (Tensor3D type)를 먼저 동적 할당하고 연산이 완료된 다음 pointer를 반환 
		int nH, nW, nC_in_actual;
		input->get_info(nH, nW, nC_in_actual);

		const int pad = fK / 2;
		const int useC = min(fC_in, nC_in_actual);

		Tensor3D* output = new Tensor3D(nH, nW, fC_out);

		double*** in = input->get_tensor();
		double*** out = output->get_tensor();
		double**** w = weight_tensor;
		double* b = bias_tensor;

		// #pragma omp parallel for collapse(2) schedule(static)
		// for (int y = 0; y < nH; ++y) {
		// 	for (int x = 0; x < nW; ++x) {
		// 		double* out_px = out[y][x];  // contiguous [0..fC_out)

		// 		// Initialize with bias (vectorized)
		// 		#pragma omp simd
		// 		for (int co = 0; co < fC_out; ++co)
		// 			out_px[co] = b[co];

		// 		// Convolution
		// 		for (int ky = 0; ky < fK; ++ky) {
		// 			const int iy = y + ky - pad;
		// 			if ((unsigned)iy >= (unsigned)nH) continue;

		// 			for (int kx = 0; kx < fK; ++kx) {
		// 				const int ix = x + kx - pad;
		// 				if ((unsigned)ix >= (unsigned)nW) continue;

		// 				for (int ci = 0; ci < useC; ++ci) {
		// 					const double v = in[iy][ix][ci];
		// 					double* w_co = w[ky][kx][ci]; // contiguous across co

		// 					// FMA across Cout (vectorized)
		// 					#pragma omp simd
		// 					for (int co = 0; co < fC_out; ++co) {
		// 						out_px[co] += v * w_co[co];
		// 					}
		// 				}
		// 			}
		// 		}
		// 	}
		// }

		for (int y = 0; y < nH; ++y) {
			for (int x = 0; x < nW; ++x) {
				for (int co = 0; co < fC_out; ++co) {
					double sum = bias_tensor[co]; // bias
					for (int ky = 0; ky < fK; ++ky) {
						for (int kx = 0; kx < fK; ++kx) {
							int iy = y + ky - pad;
							int ix = x + kx - pad;
							if (iy >= 0 && iy < nH && ix >= 0 && ix < nW) {
								for (int ci = 0; ci < useC; ++ci) {
									sum += input->get_elem(iy, ix, ci) * weight_tensor[ky][kx][ci][co];
								}
							}
						}
					}
					output->set_elem(y, x, co, sum);
				}
			}
		}
	
		cout  << name << " is finished" << endl;
		return output;
	};
	void get_info(string& _name, int& _fK, int& _fC_in, int& _fC_out) const override {
		// (구현할 것)
		// 동작: Layer_ReLU와 동일
		_name = name; _fK = fK; _fC_in = fC_in; _fC_out = fC_out;
	}
	void print() const override {
		// (구현할 것)
		// 동작: Layer_ReLU와 동일
		cout << "Layer_Conv: " << name << endl;
		cout << "  Kernel Size: " << fK << endl;
		cout << "  Input Channels: " << fC_in << endl;
		cout << "  Output Channels: " << fC_out << endl;
	}
};
