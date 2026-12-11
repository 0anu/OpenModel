# Hardware compatibility

Development and import verification used macOS arm64 with 10 logical CPUs, 16 GiB memory, roughly 37 GiB available disk at discovery, Python 3.12.15, and Node 22.23.3. PyTorch reported CUDA and MPS unavailable in the test process. Meta initialization works without either accelerator. The resource endpoint reports physical memory and free disk, and the device endpoint reports what the running PyTorch build can access.

Linux and other macOS machines should use compatible Python and PyTorch wheels. They have not been tested in this milestone. Pretrained inference, precision selection and GPU memory measurements are future milestones.
