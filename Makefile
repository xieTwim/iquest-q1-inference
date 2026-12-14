# Parallel Hopper (sm_90a) C++20/CUDA build.
# Build artifacts (.o, .so) land in $(IQ1_CACHE), outside the source tree.
IQ1_CACHE ?= /tmp/iq1_engine
CACHE ?= $(IQ1_CACHE)
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CXX ?= g++
LIB := $(CACHE)/libiq1_engine.so
CU := gptq_bd128_pack gptq_bd128_w2_pack tp_moe_w2_v2 \
      dense_qkvo dense_qkvo_w4_v2 shortctx_bf16_attn iq1_gqa_bf16_h200_q16 tp_moe_w4 tp_moe_e1 lamport_tp8_router_plan prefill_w4_moe_v2 bf16_quant_refine \
      lmhead_w4_l2_v2 apex_post_attn_p2p_router tp8_mtp_turbo nvls_fused_ar p2p_h200 mtp_lmhead graph_while
CPP := engine_rt loader
OBJ := $(addprefix $(CACHE)/,$(addsuffix .o,$(CU) $(CPP)))
HDR := $(sort $(wildcard csrc/*.h csrc/*.cuh))
COMMON := -O3 -std=c++20 -Icsrc -I$(CUDA_HOME)/include
CUFLAGS := $(COMMON) -DC176_CS=2 -gencode=arch=compute_90a,code=sm_90a --threads 4 \
           -Xptxas=-v,--warn-on-spills --expt-relaxed-constexpr -Xcompiler=-fPIC,-pthread

.PHONY: all clean
all: $(LIB)
$(CACHE):
	mkdir -p $@
$(CACHE)/gptq_bd128_pack.o: csrc/quant_online.cu
$(CACHE)/%.o: csrc/%.cu $(HDR) Makefile | $(CACHE)
	$(NVCC) $(CUFLAGS) -c $< -o $@
$(CACHE)/%.o: csrc/%.cpp $(HDR) Makefile | $(CACHE)
	$(CXX) $(COMMON) -fPIC -pthread -c $< -o $@
$(LIB): $(OBJ)
	$(CXX) -shared -Wl,-z,defs -Wl,-rpath,$(CUDA_HOME)/lib64 -o $@.tmp $^ -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib64/stubs -L$(CUDA_HOME)/lib -L$(CUDA_HOME)/lib/stubs -lcudart -lcuda -lpthread
	mv $@.tmp $@
clean:
	rm -rf $(CACHE)/libiq1_engine.so $(CACHE)/*.o
