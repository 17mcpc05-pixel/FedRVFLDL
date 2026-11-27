import tensorflow as tf
from sklearn.preprocessing import normalize
def rvfldl(X, N):
	K=X.shape[0]
	L=K #no. of hidden neurons=dimensionality
	runs=10
	X0=np.empty((2*K,N))
	D0=np.empty((d,2*K))
	W0=np.empty((classes,2*K))
	#D_act=np.empty(d,K)
	for r in range(runs):
	    X_act=np.empty_like(X).reshape((K,N))
	    X_new=np.empty_like(X0)
    	
	    print(X_act.shape)
    
	for i in range(X.shape[1]):
        	wts=np.random.randn(K,K).reshape((K,K))
	        bias=np.random.sample(L)
        for j in range(L):
        #print(j,type(bias),type(wts[:,j]),type(bias[j]))
        #wts[:,j]=np.random.sample((K,)).reshape((K,1))
        #print(wts[:,j].dot(X[:,i])+bias[j])
        #zero=np.zeros(K)
        #X_act[j,k]= np.exp((wts.T).dot(X[:,k].reshape((K,1)))+bias[k])/tf.reduce_sum((wts.T).dot(X[:,i].reshape((K,1)))+bias[k])#[:,i],axis=-1)
            X_act[j,i]=np.max((0.0,int(wts[:,j].dot(X[:,i])+bias[j])))#ReLU
    X_new=np.concatenate((X,X_act),axis=0)    
    Gram_Xnew=X_new.dot(X_new.T)
    mu=0.01
    I=np.identity((2*K))
    W_new=((H.T).dot(X_new.T)).dot(np.linalg.inv(Gram_Xnew+mu*I))
    W0=W0+W_new
    D_new=((train_x.T).dot(X_new.T)).dot(np.linalg.inv(Gram_Xnew+mu*I))
    D0=D0+D_new
