rm -rf llama.cpp
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp && cmake -B build . && cmake --build build --config Release