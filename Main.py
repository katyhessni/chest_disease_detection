import os
import numpy as np
import time
import sys

from ChexnetTrainer import ChexnetTrainer
from memory_profiler import profile


#Import os Library
import os
print(os.getcwd())
os.chdir("/home/hesni/chexnet_master_unzip/chexnet-master")
print(os.getcwd())

#print the current process id
print (os.getpid())


import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
#-------------------------------------------------------------------------------- 
@profile(stream=open('memory_profile.log', 'w+'))
def main (image=None):
    
    return runTest(image)
    # runTrain()
  
#--------------------------------------------------------------------------------   

def runTrain():
    
    DENSENET121 = 'DENSE-NET-121'
    DENSENET169 = 'DENSE-NET-169'
    DENSENET201 = 'DENSE-NET-201'
    
    timestampTime = time.strftime("%H%M%S")
    timestampDate = time.strftime("%d%m%Y")
    timestampLaunch = timestampDate + '-' + timestampTime
    
    #---- Path to the directory with images
    # pathDirData = '/home/hesni/chexnet_master_unzip/chexnet-master/database'
    from glob import glob
    pathDirData ='/home/hesni/unzip_NIH14/'
    
    
    
    #---- Paths to the files with training, validation and testing sets.
    #---- Each file should contains pairs [path to image, output vector]
    #---- Example: images_011/00027736_001.png 0 0 0 0 0 0 0 0 0 0 0 0 0 0
    pathFileTrain = '/home/hesni/chexnet_master_unzip/chexnet-master/dataset/train_1.txt'
    pathFileVal = '/home/hesni/chexnet_master_unzip/chexnet-master/dataset/val_1.txt'
    pathFileTest = '/home/hesni/chexnet_master_unzip/chexnet-master/dataset/test_1.txt'
    
    #---- Neural network parameters: type of the network, is it pre-trained 
    #---- on imagenet, number of classes
    nnArchitecture = DENSENET121
    nnIsTrained = True
    nnClassCount = 14
    
    #---- Training settings: batch size, maximum number of epochs
    trBatchSize = 128
    # trBatchSize = 1

    trMaxEpoch = 100
    # trMaxEpoch = 5

    
    #---- Parameters related to image transforms: size of the down-scaled image, cropped image
    imgtransResize = 256
    imgtransCrop = 224
        
    pathModel = 'm-' + timestampLaunch + '.pth.tar'
    
    print ('Training NN architecture = ', nnArchitecture)
    ChexnetTrainer.train(pathDirData, pathFileTrain, pathFileVal, nnArchitecture, nnIsTrained, nnClassCount, trBatchSize, trMaxEpoch, imgtransResize, imgtransCrop, timestampLaunch, None)
    print('not running test just saving the weights')
    # print ('Testing the trained model')
    # ChexnetTrainer.test(pathDirData, pathFileTest, pathModel, nnArchitecture, nnClassCount, nnIsTrained, trBatchSize, imgtransResize, imgtransCrop, timestampLaunch)

#-------------------------------------------------------------------------------- 

def runTest(image=None):
    
    pathDirData ='/home/hesni/unzip_NIH14/'
    
    pathFileTest = '/home/hesni/chexnet_master_unzip/chexnet-master/dataset/test_1_1.txt'

    nnArchitecture = 'DENSE-NET-121'
    nnIsTrained = True
    nnClassCount = 14
    # trBatchSize=1
    trBatchSize = 16
    imgtransResize = 256
    imgtransCrop = 224
    
    pathModel = '/home/hesni/chexnet_master_unzip/chexnet-master/m-28032024-115248.pth.tar'
    
    timestampLaunch = ''
    
    return ChexnetTrainer.test(pathDirData, pathFileTest, pathModel, nnArchitecture, nnClassCount, nnIsTrained, trBatchSize, imgtransResize, imgtransCrop, timestampLaunch , image=None)

#-------------------------------------------------------------------------------- 

if __name__ == '__main__':
    main(image =None)





