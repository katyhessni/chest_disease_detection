import os
import numpy as np
import time
import sys

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torchvision
import torchvision.transforms as transforms
import torch.optim as optim
import torch.nn.functional as tfunc
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn.functional as func

from sklearn.metrics import roc_auc_score

from DensenetModels import DenseNet121
from DensenetModels import DenseNet169
from DensenetModels import DenseNet201
from DatasetGenerator import DatasetGenerator
from memory_profiler import profile
from tqdm import tqdm
#-------------------------------------------------------------------------------- 

class ChexnetTrainer ():

    #---- Train the densenet network 
    #---- pathDirData - path to the directory that contains images
    #---- pathFileTrain - path to the file that contains image paths and label pairs (training set)
    #---- pathFileVal - path to the file that contains image path and label pairs (validation set)
    #---- nnArchitecture - model architecture 'DENSE-NET-121', 'DENSE-NET-169' or 'DENSE-NET-201'
    #---- nnIsTrained - if True, uses pre-trained version of the network (pre-trained on imagenet)
    #---- nnClassCount - number of output classes 
    #---- trBatchSize - batch size
    #---- trMaxEpoch - number of epochs
    #---- transResize - size of the image to scale down to (not used in current implementation)
    #---- transCrop - size of the cropped image 
    #---- launchTimestamp - date/time, used to assign unique name for the checkpoint file
    #---- checkpoint - if not None loads the model and continues training
    @profile
    def train (pathDirData, pathFileTrain, pathFileVal, nnArchitecture, nnIsTrained, nnClassCount, trBatchSize, trMaxEpoch, transResize, transCrop, launchTimestamp, checkpoint):

        
        #-------------------- SETTINGS: NETWORK ARCHITECTURE
        if nnArchitecture == 'DENSE-NET-121': model = DenseNet121(nnClassCount, nnIsTrained)
        elif nnArchitecture == 'DENSE-NET-169': model = DenseNet169(nnClassCount, nnIsTrained)
        elif nnArchitecture == 'DENSE-NET-201': model = DenseNet201(nnClassCount, nnIsTrained)
        
        model = torch.nn.DataParallel(model)
        
        # if nnArchitecture == 'DENSE-NET-121': model = DenseNet121(nnClassCount, nnIsTrained).cuda()
        # elif nnArchitecture == 'DENSE-NET-169': model = DenseNet169(nnClassCount, nnIsTrained).cuda()
        # elif nnArchitecture == 'DENSE-NET-201': model = DenseNet201(nnClassCount, nnIsTrained).cuda()
        
        # model = torch.nn.DataParallel(model).cuda()
                
        #-------------------- SETTINGS: DATA TRANSFORMS
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        
        transformList = []
        transformList.append(transforms.RandomResizedCrop(transCrop))
        transformList.append(transforms.RandomHorizontalFlip())
        transformList.append(transforms.ToTensor())
        transformList.append(normalize)      
        transformSequence=transforms.Compose(transformList)

        #-------------------- SETTINGS: DATASET BUILDERS
        datasetTrain = DatasetGenerator(pathImageDirectory=pathDirData, pathDatasetFile=pathFileTrain, transform=transformSequence)
        print('dataset train' , datasetTrain)
        datasetVal =   DatasetGenerator(pathImageDirectory=pathDirData, pathDatasetFile=pathFileVal, transform=transformSequence)
        print('datasetVal' , datasetVal)     
        dataLoaderTrain = DataLoader(dataset=datasetTrain, batch_size=trBatchSize, shuffle=True,  num_workers=0, pin_memory=True)
        print('data loader train' , dataLoaderTrain)
        dataLoaderVal = DataLoader(dataset=datasetVal, batch_size=trBatchSize, shuffle=True, num_workers=0, pin_memory=True)
        print('data loader val' , dataLoaderVal)

        #-------------------- SETTINGS: OPTIMIZER & SCHEDULER
        optimizer = optim.Adam (model.parameters(), lr=0.0001, betas=(0.9, 0.999), eps=1e-08, weight_decay=1e-5)
        scheduler = ReduceLROnPlateau(optimizer, factor = 0.1, patience = 5, mode = 'min')
                
        #-------------------- SETTINGS: LOSS
        # loss = torch.nn.BCELoss(size_average = True)
        loss = torch.nn.BCELoss(reduction = 'mean')
        print('loss' , loss)
        #---- Load checkpoint 
        if checkpoint != None:
            modelCheckpoint = torch.load(checkpoint ,  map_location=torch.device('cpu'))
            model.load_state_dict(modelCheckpoint['state_dict'] , strict=False)
            optimizer.load_state_dict(modelCheckpoint['optimizer'] , strict=False)

        
        #---- TRAIN THE NETWORK
        
        lossMIN = 100000
        
        for epochID in tqdm(range (0, trMaxEpoch)):
            print('epoch id' , epochID)
            
            timestampTime = time.strftime("%H%M%S")
            timestampDate = time.strftime("%d%m%Y")
            timestampSTART = timestampDate + '-' + timestampTime
                         
            ChexnetTrainer.epochTrain (model, dataLoaderTrain, optimizer, scheduler, trMaxEpoch, nnClassCount, loss)
            lossVal, losstensor = ChexnetTrainer.epochVal (model, dataLoaderVal, optimizer, scheduler, trMaxEpoch, nnClassCount, loss)
            print('loss val **',lossVal)
            print('loss tensor ***',losstensor)
            timestampTime = time.strftime("%H%M%S")
            timestampDate = time.strftime("%d%m%Y")
            timestampEND = timestampDate + '-' + timestampTime
            # print('loss data [0]',loss.data[0])
            # scheduler.step(losstensor.data[0])
            print('1')
            scheduler.step(losstensor.item())
            print('2')
            if lossVal < lossMIN:
                print('3')
                lossMIN = lossVal 
                print('4')
                   
                torch.save({'epoch': epochID + 1, 'state_dict': model.state_dict(), 'best_loss': lossMIN, 'optimizer' : optimizer.state_dict()}, 'm-' + launchTimestamp + '.pth.tar')
                print ('Epoch [' + str(epochID + 1) + '] [save] [' + timestampEND + '] loss= ' + str(lossVal))
            else:
                print ('Epoch [' + str(epochID + 1) + '] [----] [' + timestampEND + '] loss= ' + str(lossVal))
                     
    #----------------------------------------------------------------------------------------
    @profile
    def epochTrain (model, dataLoader, optimizer, scheduler, epochMax, classCount, loss):
        
        model.train()
        
        for batchID, (input, target) in tqdm(enumerate (dataLoader) ,  total=len(dataLoader)):
            print(len(dataLoader))
            print("batch id" , batchID)
            print("Batch Size:", len(input))
                     
            # target = target.cuda(non_blocking = True)
            target = target
   
            varInput = torch.autograd.Variable(input)
            varTarget = torch.autograd.Variable(target)         
            varOutput = model(varInput)
            
            lossvalue = loss(varOutput, varTarget)
            print('loss value' , lossvalue) 
            optimizer.zero_grad()
            lossvalue.backward()
            optimizer.step()
        
    #-------------------------------------------------------------------------------- 
    
    @profile
    def epochVal(model, dataLoader,optimizer, scheduler, epochMax, classCount, loss):
        model.eval()

        lossVal = 0
        lossValNorm = 0
        losstensorMean = 0
        
        for i, (input, target) in enumerate(dataLoader):
            print('start loop in epochval:', i)
            
            with torch.no_grad():
                varInput = torch.autograd.Variable(input)
                varTarget = torch.autograd.Variable(target)

                varOutput = model(varInput)
                losstensor = loss(varOutput, varTarget)
                
                lossVal += losstensor.item()
                lossValNorm += 1
                losstensorMean += losstensor

            print('end loop in epochval:', i)

        print('end of all loop (val)')
        outLoss = lossVal / lossValNorm
        losstensorMean = losstensorMean / lossValNorm
        
        return outLoss, losstensorMean

    
    
    #---------------------------------------------------------------------------------------
    # @profile
    # def epochVal (model, dataLoader, optimizer, scheduler, epochMax, classCount, loss):
        
    #     model.eval ()
        
    #     lossVal = 0
    #     lossValNorm = 0
        
    #     losstensorMean = 0
    #     print('len data loader val:' , len(dataLoader))
    #     for i, (input, target) in enumerate (dataLoader):
            
    #         print('start loop in epochval:' , '' , i)
            
    #         # target = target.cuda(non_blocking=True)
                 
    #         # varInput = torch.autograd.Variable(input, volatile=True)
    #         # varTarget = torch.autograd.Variable(target, volatile=True) 
    #         target = target  
            
    #         varInput = torch.autograd.Variable(input)
    #         varTarget = torch.autograd.Variable(target) 
             
    #         varOutput = model(varInput)
            
    #         losstensor = loss(varOutput, varTarget)
    #         print('loss tensor val' , losstensor)
    #         losstensorMean += losstensor
    #         print('loss tensor mean', losstensorMean)
    #         ##tr
    #         # lossVal += losstensor.data[0]
    #         lossVal += losstensor.item()
    #         print('loss val' , lossVal)

    #         lossValNorm += 1
    #         print('end loop in epochval:' , '' , i)
    #         del input, target, varInput, varTarget, varOutput, losstensor

    #     print('end of all loop (val)')
    #     outLoss = lossVal / lossValNorm
    #     print('outLoss val' , outLoss )
    #     losstensorMean = losstensorMean / lossValNorm
    #     print('loss tensor mean all', losstensorMean)
        
    #     return outLoss, losstensorMean
               
    #--------------------------------------------------------------------------------     
     
    #---- Computes area under ROC curve 
    #---- dataGT - ground truth data
    #---- dataPRED - predicted data
    #---- classCount - number of classes
    
    def computeAUROC (dataGT, dataPRED, classCount):
        
        outAUROC = []
        
        datanpGT = dataGT.cpu().numpy()
        datanpPRED = dataPRED.cpu().numpy()
        
        for i in range(classCount):
            try:
                outAUROC.append(roc_auc_score(datanpGT[:, i], datanpPRED[:, i]))
            except ValueError:
                pass
            
        return outAUROC
        
        
    #--------------------------------------------------------------------------------  
    
    #---- Test the trained network 
    #---- pathDirData - path to the directory that contains images
    #---- pathFileTrain - path to the file that contains image paths and label pairs (training set)
    #---- pathFileVal - path to the file that contains image path and label pairs (validation set)
    #---- nnArchitecture - model architecture 'DENSE-NET-121', 'DENSE-NET-169' or 'DENSE-NET-201'
    #---- nnIsTrained - if True, uses pre-trained version of the network (pre-trained on imagenet)
    #---- nnClassCount - number of output classes 
    #---- trBatchSize - batch size
    #---- trMaxEpoch - number of epochs
    #---- transResize - size of the image to scale down to (not used in current implementation)
    #---- transCrop - size of the cropped image 
    #---- launchTimestamp - date/time, used to assign unique name for the checkpoint file
    #---- checkpoint - if not None loads the model and continues training
    
    def test (pathDirData, pathFileTest, pathModel, nnArchitecture, nnClassCount, nnIsTrained, trBatchSize, transResize, transCrop, launchTimeStamp , image=None):   
        
        
        CLASS_NAMES = [ 'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia',
                'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']
        
        cudnn.benchmark = True
        
        #-------------------- SETTINGS: NETWORK ARCHITECTURE, MODEL LOAD
        # if nnArchitecture == 'DENSE-NET-121': model = DenseNet121(nnClassCount, nnIsTrained).cuda()
        # elif nnArchitecture == 'DENSE-NET-169': model = DenseNet169(nnClassCount, nnIsTrained).cuda()
        # elif nnArchitecture == 'DENSE-NET-201': model = DenseNet201(nnClassCount, nnIsTrained).cuda()
        
        # model = torch.nn.DataParallel(model).cuda() 
        
        if nnArchitecture == 'DENSE-NET-121': model = DenseNet121(nnClassCount, nnIsTrained)
        elif nnArchitecture == 'DENSE-NET-169': model = DenseNet169(nnClassCount, nnIsTrained)
        elif nnArchitecture == 'DENSE-NET-201': model = DenseNet201(nnClassCount, nnIsTrained)
        
        model = torch.nn.DataParallel(model)
        
        
        modelCheckpoint = torch.load(pathModel ,  map_location=torch.device('cpu'))
        model.load_state_dict(modelCheckpoint['state_dict'] , strict=False)

        #-------------------- SETTINGS: DATA TRANSFORMS, TEN CROPS
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        
        #-------------------- SETTINGS: DATASET BUILDERS
        transformList = []
        transformList.append(transforms.Resize(transResize))
        transformList.append(transforms.TenCrop(transCrop))
        transformList.append(transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(crop) for crop in crops])))
        transformList.append(transforms.Lambda(lambda crops: torch.stack([normalize(crop) for crop in crops])))
        transformSequence=transforms.Compose(transformList)
        
        datasetTest = DatasetGenerator(pathImageDirectory=pathDirData, pathDatasetFile=pathFileTest, transform=transformSequence , image=None)
        dataLoaderTest = DataLoader(dataset=datasetTest, batch_size=trBatchSize, num_workers=0, shuffle=True, pin_memory=True)
        
        # outGT = torch.FloatTensor().cuda()
        # outPRED = torch.FloatTensor().cuda()
        
        outGT = torch.FloatTensor()
        outPRED = torch.FloatTensor()
       
        model.eval()
        
        for i, (input, target) in enumerate(dataLoaderTest):
            
            # target = target.cuda()
            target=target
            outGT = torch.cat((outGT, target), 0)
            
            bs, n_crops, c, h, w = input.size()
            # print(input.size())
            # varInput = torch.autograd.Variable(input.view(-1, c, h, w).cuda(), volatile=True)
            varInput = torch.autograd.Variable(input.view(-1, c, h, w))

            
            out = model(varInput)
            # print(out.size())
            outMean = out.view(bs, n_crops, -1).mean(1)
            # print(outMean.size())
            # print(outMean.data.size())
            outPRED = torch.cat((outPRED, outMean.data), 0)
            # print(outPRED)
            preds = torch.max(outMean, 1)
            print(CLASS_NAMES[preds.indices.item()])
            
            
            with open("output.txt", "w") as file:
                file.write(CLASS_NAMES[preds.indices.item()])
        # aurocIndividual = ChexnetTrainer.computeAUROC(outGT, outPRED, nnClassCount)
        # aurocMean = np.array(aurocIndividual).mean()
        
        # print ('AUROC mean ', aurocMean)
        
        # for i in range (0, len(aurocIndividual)):
        #     print (CLASS_NAMES[i], ' ', aurocIndividual[i])
        
        
        return CLASS_NAMES[preds.indices.item()]
    
    
        # for i, (input, target) in enumerate(dataLoaderTest):
            
        #     target = target
        #     outGT = torch.cat((outGT, target), 0)
            
        #     bs, n_crops, c, h, w = input.size()
            
        #     varInput = torch.autograd.Variable(input.view(-1, c, h, w))
            
        #     out = model(varInput)
        #     outMean = out.view(bs, n_crops, -1).mean(1)
            
        #     outPRED = torch.cat((outPRED, outMean.data), 0)

        # aurocIndividual = ChexnetTrainer.computeAUROC(outGT, outPRED, nnClassCount)
        # aurocMean = np.array(aurocIndividual).mean()
        
        # print ('AUROC mean ', aurocMean)
        
        # for i in range (0, len(aurocIndividual)):
        #     print (CLASS_NAMES[i], ' ', aurocIndividual[i])
        
     
        # return
#-------------------------------------------------------------------------------- 





