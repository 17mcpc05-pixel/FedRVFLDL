import numpy as np
import node
import FusionCenter
import scipy.io as sio
import multiprocessing
import time

if __name__ == '__main__':

    t0 = time.time()
    N = 3  # 
    atom_num = 20  # 

    # 
    data = []
    # data_all = np.loadtxt('zc34600.csv', delimiter=',')
    # data_all = data_all.T
    data_all_mat = sio.loadmat('CSTHTAI.mat')
    data_all = data_all_mat['TrainData']
    data_part = data_all[:, 0:2000]
    data_part = data_part.astype(np.float)
    data_num = data_part.shape[1]
    node_data_num = int(data_num / N)  # 
    for i in range(0, N):
        data.append(data_part[:, i * node_data_num:(i + 1) * node_data_num])

    weight = []
    for i in range(0, N):
        weight.append(1 / N)

    # network = np.ones((N, N))
    # network = network - np.eye(N)
    # # network = np.zeros((N, N))
    #
    # #
    # node_pipe = []
    # for i in range(0, N):
    #     node_pipe.append([])
    # for i in range(0, N):
    #     for j in range(i, N):
    #         if network[i, j]:
    #             p1, p2 = multiprocessing.Pipe()
    #             node_pipe[i].append(p1)
    #             node_pipe[j].append(p2)

    # fusion center
    fusion_pipe_node = []
    fusion_pipe_fusion = []
    for i in range(0, N):
        p1, p2 = multiprocessing.Pipe()
        fusion_pipe_fusion.append(p1)
        fusion_pipe_node.append(p2)
    for m in range(0, 20):
        # 
        node_list = []
        for i in range(0, N):
            node_list.append(
                node.NODE(data=data[i], atom_num=atom_num, node_num=i, node_weight=weight[i],
                          fusion_pipe=fusion_pipe_node[i]))
            node_list[i].start()

        # fusion center
        fusion_center = FusionCenter.FusionCenter(node_pipe=fusion_pipe_fusion, N=N, weight=weight, m=m)
        fusion_center.start()

        for i in range(0, N):
            node_list[i].join()
        fusion_center.join()
        print(m)
    print(time.time() - t0)
