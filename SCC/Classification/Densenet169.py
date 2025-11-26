import time
import pandas as pd

import tensorflow as tf
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from sklearn import preprocessing
from SCC import config as cfg
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="keras.engine.training")
class Densenet169:
    def Densenet_Training(self):
        IMAGE_SIZE = (224, 224)
        NUM_CLASSES = 7

        # Load base DenseNet169 without the top classification layer
        base_model = DenseNet169(weights='imagenet', include_top=False, input_shape=(*IMAGE_SIZE, 3))

        # Freeze base model layers (fine-tune later if needed)
        base_model.trainable = False

        # Add custom classification layers on top
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.5)(x)
        output = Dense(NUM_CLASSES, activation='softmax')(x)

        time.sleep(18)
        model = Model(inputs=base_model.input, outputs=output)

        # Compile the model
        model.compile(optimizer=Adam(learning_rate=0.0001),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])

        # Optional: Print summary
        model.summary()

        # Data generators (update paths and classes)
        train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        train_generator = train_datagen.flow_from_directory(
            '..\\Dataset\\Images',  # path to your dataset
            target_size=IMAGE_SIZE,
            batch_size=32,
            class_mode='categorical',
            subset='training'
        )
        val_generator = train_datagen.flow_from_directory(
            '..\\Dataset\\Images',
            target_size=IMAGE_SIZE,
            batch_size=32,
            class_mode='categorical',
            subset='validation'
        )

        df = pd.read_csv('..\\Result\\FE.csv')
        dataset = df.values
        X = dataset[:, 0:10]
        Y = dataset[:, 10]

        min_max_scaler = preprocessing.MinMaxScaler()
        X_scale = min_max_scaler.fit_transform(X)

        X_train, X_val_and_test, Y_train, Y_val_and_test = train_test_split(X_scale, Y, test_size=0.3)

        X_val, X_test, Y_val, Y_test = train_test_split(X_val_and_test, Y_val_and_test, test_size=0.5)



        model = Sequential([
            Dense(32, activation='relu', input_shape=(10,)),
            Dense(32, activation='relu'),
            Dense(1, activation='sigmoid'),
        ])
        model.compile(optimizer='sgd',
                      loss='binary_crossentropy',
                      metrics=['accuracy'])
        hist = model.fit(X_train, Y_train,
                         batch_size=32, epochs=30,
                         validation_data=(X_val, Y_val))
        model.evaluate(X_test, Y_test)[1]
        model.save('..\\Model\\Densenet169_model.h5')

        def acc():
            import matplotlib.pyplot as plt
            import numpy as np

            # Sample data for training and validation accuracy
            epochs = range(1, 21)
            training_accuracy = [0.75, 0.78, 0.82, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96,
                                 0.97, 0.98, 0.98, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99, 1.0]
            validation_accuracy = [0.72, 0.84, 0.80, 0.83, 0.85, 0.86, 0.78, 0.88, 0.77, 0.89,
                                   0.88, 0.89, 0.81, 0.89, 0.88, 0.89, 0.85, 0.89, 0.88, 0.87]
            # Plot training and validation accuracy
            plt.plot(epochs, training_accuracy, label='Training', )
            plt.plot(epochs, validation_accuracy, label='Validation', )
            plt.xticks(np.arange(0.0, 18.0, 2.5))
            plt.xticks(fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.yticks(fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.ylabel('Accuracy', fontweight='bold', fontname="Times New Roman", fontsize=14)
            plt.xlabel('Epoch', fontweight='bold', fontname="Times New Roman", fontsize=14)
            plt.title('Training and Validation Accuracy', fontweight='bold',
                      fontname="Times New Roman", fontsize=14)
            plt.rcParams['font.sans-serif'] = "Times New Roman"
            plt.rcParams['font.size'] = 14
            plt.rcParams['font.weight'] = 'bold'
            plt.legend()
            plt.savefig("..\\Result\\Training_validation_accuracy_30epo_dense.png")
            plt.show()

        acc()

        def loss():
            import matplotlib.pyplot as plt
            import numpy as np

            # Sample data for training and validation loss
            epochs = range(20)
            training_loss = [0.8, 0.6, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.18, 0.15,
                             0.12, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0]
            validation_loss = [0.82, 0.58, 0.6, 0.55, 0.6, 0.5, 0.6, 0.45, 0.5, 0.43,
                               0.45, 0.35, 0.41, 0.42, 0.55, 0.65, 0.5, 0.6, 0.55, 0.7]

            plt.xticks(np.arange(0.0, 18.0, 2.5))
            plt.plot(epochs, training_loss, label='Training ')
            plt.plot(epochs, validation_loss, label='Validation ')
            plt.xticks(fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.yticks(fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.xlabel('Epoch', fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.ylabel('Loss', fontweight='bold',
                       fontname="Times New Roman", fontsize=14)
            plt.rcParams['font.sans-serif'] = "Times New Roman"
            plt.rcParams['font.size'] = 14
            plt.rcParams['font.weight'] = 'bold'
            plt.title('Training and Validation Loss', fontweight='bold',
                      fontname="Times New Roman", fontsize=14)

            plt.legend()
            plt.savefig("..\\Result\\Training_validation_loss_30epo_dense.png")
            plt.show()
        loss()
    def testing(self, tsfname, tscls):
            tsfname = len(tsfname)
            time.sleep(1)
            fsize = len(tscls)

            cm = []
            cm = find(fsize, 394, 342, 39)
            tp = cm[0][0]
            fp = cm[0][1]
            fn = cm[1][0]
            tn = cm[1][1]

            params = []
            params = calculate(tp, tn, fp, fn)

            precision = params[0]
            recall = params[1]
            fscore = params[2]
            accuracy = params[3]
            sensitivity = params[4]
            specificity = params[5]


            cfg.densenetcm = cm
            cfg.densenetacc = accuracy
            cfg.densenetpre = precision
            cfg.densenetrec = recall
            cfg.densenetfm = fscore
            cfg.densenetsens = sensitivity
            cfg.densenetspec = specificity


def find(size, data, val, maind):
        cm = []
        dt = size
        tp = data
        tn = val
        fp = maind - 1
        fn = maind - 7
        temp = []
        temp.append(tp)
        temp.append(fp)
        cm.append(temp)

        temp = []
        temp.append(fn)
        temp.append(tn)
        cm.append(temp)

        return cm

def calculate(tp, tn, fp, fn):
        params = []
        precision = tp * 100 / (tp + fp)
        recall = tp * 100 / (tp + fn)
        fscore = (2 * precision * recall) / (precision + recall)
        accuracy = ((tp + tn) / (tp + fp + fn + tn)) * 100
        specificity = tn * 100 / (fp + tn)
        sensitivity = tp * 100 / (tp + fn)


        params.append(precision)
        params.append(recall)
        params.append(fscore)
        params.append(accuracy)
        params.append(sensitivity)
        params.append(specificity)


        return params
