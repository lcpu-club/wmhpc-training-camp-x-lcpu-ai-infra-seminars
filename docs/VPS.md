连接方式：
ssh -p 10029 01097660@221.238.13.179
例：手机号为 13812345678，用户名就是 12345678。登录使用报名表中提交的 SSH 公钥，无需密码。

说明：
Slurm 队列：lcpu-infra（已设为默认，无需指定）
单个任务最长运行 15 分钟，每位用户最多同时使用 4 张 GPU
每人家目录额度 100 GiB，家目录在节点间共享

已为大家全部安装好了 uv，并配置了共享依赖缓存，uv add torch 应该会比较快

！！默认登陆进入登陆节点，无法直接使用GPU，需要通过slurm申请GPU！！

例：申请一张 GPU 的交互环境：
srun -G 1 --time=00:15:00 --pty bash
提交批处理任务：
sbatch -G 1 --time=00:15:00 job.sh
查看队列和资源：
sinfo
squeue

如需连接vscode，需补充如下配置到 ～/.ssh/config

Host lcpu-5090-vscode
    HostName slurm-login
    User <手机号后8位>
    IdentityFile ~/.ssh/id_rsa # 替换为你的私钥
    IdentitiesOnly yes
    ProxyCommand ssh -T -p 10029 -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes %r@221.238.13.179 "exec nc 127.0.0.1 22"