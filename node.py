import numpy as np
from OMP import omp
from FISTA import fista
import scipy.io as sio
import multiprocessing
from myksvd import KSVD
import time


class NODE(multiprocessing.Process):
    def __init__(self, data, atom_num, node_num, node_weight, fusion_pipe):
        multiprocessing.Process.__init__(self)
        self.node_num = node_num  
        self.data = data  
        self.data_dim = data.shape[0]  
        self.data_num = data.shape[1]  
        self.atom_num = atom_num  
        self.exchange_step = 6  
        self.nonzero = 1  
        self.weight = node_weight  
        
        self.dictionary = self.data[:, np.random.randint(0, self.data_num, self.atom_num)]
        for k in range(0, self.atom_num):
            self.dictionary[:, k] = self.dictionary[:, k] / np.linalg.norm(self.dictionary[:, k], 2)  
        self.step = 0  
        self.fusion_pipe = fusion_pipe  

    def run(self) -> None:
        my_ksvd = KSVD(n_components=self.atom_num, n_nonzero_coefs=self.nonzero, max_iter=self.exchange_step)
        while True:
            self.dictionary = my_ksvd.fit(self.data, self.dictionary)
            self.exchange()
            self.step += 1
            if self.step == 5:
                break

    
    def exchange(self):
        
        self.fusion_pipe.send(self.dictionary)
        
        self.dictionary = self.fusion_pipe.recv()



