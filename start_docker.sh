docker run -d \
    --gpus all \
    --ipc=host \
    --shm-size=16gb \
    --name liuql_slime \
    --add-host=host.docker.internal:host-gateway \
    -v /cnic/data/liuql/slime_install:/workspace \
    -v /cnic/data/liuql/model:/model \
    -v /cnic/data/liuql/dataset:/dataset \
    -w /workspace \
    --restart unless-stopped \
    slimerl/slime:latest \
    tail -f /dev/null