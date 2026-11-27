import os
import SimpleITK as sitk
import pandas as pd
from tqdm import tqdm
import numpy as np
import h5py
import random

def save_as_hdf5(data, save_path, key):
    hdf5_file = h5py.File(save_path, 'a')
    hdf5_file.create_dataset(key, data=data)
    hdf5_file.close()

def csv_reader_single(csv_file,key_col=None,value_col=None):
    '''
    Extracts the specified single column, return a single level dict.
    The value of specified column as the key of dict.

    Args:
    - csv_file: file path
    - key_col: string, specified column as key, the value of the column must be unique. 
    - value_col: string,  specified column as value
    '''
    file_csv = pd.read_csv(csv_file)
    key_list = file_csv[key_col].values.tolist()
    value_list = file_csv[value_col].values.tolist()
    
    target_dict = {}
    for key_item,value_item in zip(key_list,value_list):
        target_dict[key_item] = value_item

    return target_dict

def store_images_labels_2d(save_path, patient_id, cts, labels):

    for i in range(labels.shape[0]):
        ct = cts[:,i,:,:]
        lab = labels[i,:,:]

        hdf5_file = h5py.File(os.path.join(save_path, '%s_%d.hdf5' % (patient_id, i)), 'w')
        hdf5_file.create_dataset('ct', data=ct.astype(np.int16))
        hdf5_file.create_dataset('seg', data=lab.astype(np.uint8))
        hdf5_file.close()


def make_segdata(base_dir,label_dir,output_dir,removeslices):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    data_dir_2d = os.path.join(output_dir,'data_2d')
    if not os.path.exists(data_dir_2d):
        os.makedirs(data_dir_2d)
    data_dir_3d = os.path.join(output_dir,'data_3d')
    if not os.path.exists(data_dir_3d):
        os.makedirs(data_dir_3d)

    count = 0

    pathlist = [path.split('_')[0] for path in os.listdir(base_dir) if 'nii.gz' in path]
    pathlist = list(set(pathlist))
    print(len(pathlist))
    count_removed_slices=0

    for path in tqdm(pathlist):
        seg = sitk.ReadImage(os.path.join(label_dir,path + '.nii.gz'))

        seg_image = sitk.GetArrayFromImage(seg).astype(np.uint8)
        seg_image[seg_image>=2] = 1
        #if np.max(seg_image) == 0:
        #    continue

        #in_1:T2; in_2:ADC in_3:hbv
        #adc as in_2 as this is used in Picai data
        in_1 = sitk.ReadImage(os.path.join(base_dir,path + '_0001.nii.gz'))
        in_2 = sitk.ReadImage(os.path.join(base_dir,path + '_0003.nii.gz'))
        in_3 = sitk.ReadImage(os.path.join(base_dir,path + '_0002.nii.gz'))

        in_1 = sitk.GetArrayFromImage(in_1).astype(np.float32)
        in_2 = sitk.GetArrayFromImage(in_2).astype(np.float32)
        in_3 = sitk.GetArrayFromImage(in_3).astype(np.float32)
        img = np.stack((in_1,in_2,in_3),axis=0)

        if removeslices:
            #remove slices with many zeros due to registration
            #everything with more than 20% zeros are removed
            #based on hbv image
            mask_slice=(np.sum(in_3==0,axis=(1,2))/np.size(in_3[0])*100)<20
            num_slice_remove=np.sum(mask_slice==False)
            num_slice=in_1.shape[0]
            if num_slice_remove>num_slice//2:
                print('Warning: Too many slices ({:d} of {:d})'
                      'are removed for {} skipping'.format(num_slice_remove,num_slice,path))
                continue
            elif num_slice_remove>6:
                print('Warning: Many slices ({:d} of {:d})'
                      'are removed for {}'.format(num_slice_remove,num_slice,path))
            img=img[:,mask_slice]
            seg_image=seg_image[mask_slice]

        if img.shape[-1] != 432:
            print("Wrong Dimension: {} ({})".format(os.path.join(base_dir,path + '_0001.nii.gz'),
                                                    img.shape))
            continue

        hdf5_path = os.path.join(data_dir_3d, str(count) + '.hdf5')

        save_as_hdf5(img,hdf5_path,'ct')
        save_as_hdf5(seg_image,hdf5_path,'seg')

        store_images_labels_2d(data_dir_2d,count,img,seg_image)

        count += 1
        count_removed_slices += num_slice_remove

    print(count)
    print(f'Total amount of slices removed: {count_removed_slices}')

def make_semidata(base_dir,label_dir,output_dir,test_dir,seg_dir,csv_path):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    data_dir_2d = os.path.join(output_dir,'data_2d')
    if not os.path.exists(data_dir_2d):
        os.makedirs(data_dir_2d)
    data_dir_3d = os.path.join(output_dir,'data_3d')
    if not os.path.exists(data_dir_3d):
        os.makedirs(data_dir_3d)

    label_dict = csv_reader_single(csv_path, key_col='id', value_col='label')

    count = 0

    # collect paths
    pathlist_test_dir = ['_'.join(path.split('_')[:2]) for path in os.listdir(test_dir)]
    pathlist_test_dir = list(set(pathlist_test_dir))

    pathlist_base_dir = ['_'.join(path.split('_')[:2]) for path in os.listdir(base_dir)]
    pathlist_base_dir = list(set(pathlist_base_dir))

    # generate random IDs
    rand_list = list(range(len(pathlist_test_dir) + len(pathlist_base_dir)))
    random.shuffle(rand_list)
    print(rand_list)

    for path in tqdm(pathlist_test_dir):
        seg_image = np.load(os.path.join(seg_dir,path + '.npy')).astype(np.uint8)

        seg_image *= int(label_dict[path])

        in_1 = sitk.ReadImage(os.path.join(test_dir,path + '_0000.nii.gz'))
        in_2 = sitk.ReadImage(os.path.join(test_dir,path + '_0001.nii.gz'))
        in_3 = sitk.ReadImage(os.path.join(test_dir,path + '_0002.nii.gz'))
        

        in_1 = sitk.GetArrayFromImage(in_1).astype(np.int16)
        in_2 = sitk.GetArrayFromImage(in_2).astype(np.int16)
        in_3 = sitk.GetArrayFromImage(in_3).astype(np.int16)
        img = np.stack((in_1,in_2,in_3),axis=0)

        outc = rand_list[count]

        hdf5_path = os.path.join(data_dir_3d, str(outc) + '.hdf5')

        save_as_hdf5(img,hdf5_path,'ct')
        save_as_hdf5(seg_image,hdf5_path,'seg')

        store_images_labels_2d(data_dir_2d,outc,img,seg_image)

        count += 1

    for path in tqdm(pathlist_base_dir):
        seg = sitk.ReadImage(os.path.join(label_dir,path + '.nii.gz'))

        seg_image = sitk.GetArrayFromImage(seg).astype(np.uint8)
        seg_image[seg_image==2] = 1
        seg_image[seg_image>2] = 2

        in_1 = sitk.ReadImage(os.path.join(base_dir,path + '_0000.nii.gz'))
        in_2 = sitk.ReadImage(os.path.join(base_dir,path + '_0001.nii.gz'))
        in_3 = sitk.ReadImage(os.path.join(base_dir,path + '_0002.nii.gz'))

        in_1 = sitk.GetArrayFromImage(in_1).astype(np.int16)
        in_2 = sitk.GetArrayFromImage(in_2).astype(np.int16)
        in_3 = sitk.GetArrayFromImage(in_3).astype(np.int16)
        img = np.stack((in_1,in_2,in_3),axis=0)

        outc = rand_list[count]


        hdf5_path = os.path.join(data_dir_3d, str(outc) + '.hdf5')

        save_as_hdf5(img,hdf5_path,'ct')
        save_as_hdf5(seg_image,hdf5_path,'seg')

        store_images_labels_2d(data_dir_2d,outc,img,seg_image)

        count += 1


if __name__ == "__main__":
    phase = 'seg'
    base_dir = '../nnUNet_raw_data/Task2201_picai_baseline/imagesTr'
    label_dir = '../nnUNet_raw_data/Task2201_picai_baseline/labelsTr'    
    output_dir = './dataset/segdata'
    test_dir = 'path/to/nnUNet_test_data'
    seg_dir = 'path/to/segmentation_result'
    csv_path = 'path/to/classification_result'
    if phase == 'seg':
        make_segdata(base_dir,label_dir,output_dir)
    else:
        make_semidata(base_dir,label_dir,output_dir,test_dir,seg_dir,csv_path)
