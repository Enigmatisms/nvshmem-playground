if [ ! -d build ]; then
    mkdir ./build
fi

cd build

# single node does not GDRCOPY (inter-node comm lib)
cmake -DNVSHMEM_USE_GDRCOPY=OFF ..