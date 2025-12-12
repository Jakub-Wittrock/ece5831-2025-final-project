import numpy as np
import os

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

class CustomNet:

    def __init__(self, target_size=(30, 30, 3), base_path='Sign Images'):
        self.input_shape = target_size
        # Paths
        self.base_path = base_path
        self.train_path = os.path.join(base_path, 'Train')
        self.test_path = os.path.join(base_path, 'Test1')

        self.test_options = {
            "rotation_range": 0,
            "width_shift_range": 0,
            "height_shift_range": 0,
            "brightness_range": (1, 1),
            "target_size": target_size[:2],
            "batch_size": 32,
            "color_mode": "rgb"
        }
        self.train_options = {
            "rotation_range": 10,
            "width_shift_range": 10,
            "height_shift_range": 10,
            "brightness_range": (1, 1),
            "target_size": target_size[:2],
            "batch_size": 32,
            "color_mode": "rgb"
        }
        self.valid_options = self.train_options.copy()

        self.classes = {
            0:'Speed limit (20km/h)',
            1:'Speed limit (30km/h)', 
            2:'Speed limit (50km/h)', 
            3:'Speed limit (60km/h)', 
            4:'Speed limit (70km/h)', 
            5:'Speed limit (80km/h)', 
            6:'End of speed limit (80km/h)', 
            7:'Speed limit (100km/h)', 
            8:'Speed limit (120km/h)', 
            9:'No passing', 
            10:'No passing veh over 3.5 tons', 
            11:'Right-of-way at intersection', 
            12:'Priority road', 
            13:'Yield', 
            14:'Stop', 
            15:'No vehicles', 
            16:'Veh > 3.5 tons prohibited', 
            17:'No entry', 
            18:'General caution', 
            19:'Dangerous curve left', 
            20:'Dangerous curve right', 
            21:'Double curve', 
            22:'Bumpy road', 
            23:'Slippery road', 
            24:'Road narrows on the right', 
            25:'Road work', 
            26:'Traffic signals', 
            27:'Pedestrians', 
            28:'Children crossing', 
            29:'Bicycles crossing', 
            30:'Beware of ice/snow',
            31:'Wild animals crossing', 
            32:'End speed + passing limits', 
            33:'Turn right ahead', 
            34:'Turn left ahead', 
            35:'Ahead only', 
            36:'Go straight or right', 
            37:'Go straight or left', 
            38:'Keep right', 
            39:'Keep left', 
            40:'Roundabout mandatory', 
            41:'End of no passing', 
            42:'End no passing veh > 3.5 tons'
        }
        self.classes_count = len(self.classes)
        self.model = None
        self.train_generator = None
        self.valid_generator = None
        self.test_gen = None

        self.prepare_generators()

    def load_model(self, model_path):
        self.model = load_model(model_path)
        target_size = self.model.input_shape[1:3]
        self.test_options["target_size"] = target_size

    def _get_model(self, show_summary=False):
        model = Sequential([
            Input(shape=self.input_shape),
            Conv2D(32, kernel_size=(5, 5), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(64, kernel_size=(3, 3), activation='relu'),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(64, activation='relu'),
            Dense(self.classes_count, activation='softmax'),
        ])
        if show_summary:
            model.summary()
        return model

    def _prepare_test_gen(self):
        test_datagen = ImageDataGenerator(
            rotation_range=self.test_options["rotation_range"],
            width_shift_range=self.test_options["width_shift_range"],
            height_shift_range=self.test_options["height_shift_range"],
            brightness_range=self.test_options["brightness_range"],
            rescale=1./255
        )
        self.test_gen = test_datagen.flow_from_directory(
            self.test_path,
            target_size=self.test_options["target_size"],
            batch_size=self.test_options["batch_size"],
            class_mode='categorical',
            color_mode=self.test_options['color_mode'],
            shuffle=False
        )

    def _prepare_train_valid_gen(self, validation_split=0.2):
        datagen = ImageDataGenerator(
            rotation_range=self.train_options["rotation_range"],
            width_shift_range=self.train_options["width_shift_range"],
            height_shift_range=self.train_options["height_shift_range"],
            brightness_range=self.train_options["brightness_range"],
            rescale=1./255,
            validation_split=validation_split
        )
        self.train_generator = datagen.flow_from_directory(
            self.train_path,
            target_size=self.train_options["target_size"],
            batch_size=self.train_options["batch_size"],
            class_mode='categorical',
            subset='training',
            color_mode=self.train_options['color_mode']
        )
        self.valid_generator = datagen.flow_from_directory(
            self.train_path,
            target_size=self.train_options["target_size"],
            batch_size=self.train_options["batch_size"],
            class_mode='categorical',
            subset='validation',
            color_mode=self.valid_options['color_mode']
        )

    def prepare_generators(self):
        self._prepare_test_gen()
        self._prepare_train_valid_gen()

    def train(self, name:str, epochs=30, save_path:str='network_models', initial_learn_rate:float = 1e-4):
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        self._prepare_train_valid_gen()

        model = self._get_model()
        print("Starting training...")
        
        model.compile(
            optimizer= Adam(learning_rate=initial_learn_rate), 
            loss='categorical_crossentropy', 
            metrics=['accuracy'], 
        )

        history = model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.valid_generator
        )
        accuracy = history.history['accuracy'][-1]
        name_string = f"{name}.h5"
        save_file = os.path.join(save_path, name_string)
        model.save(save_file)
        self.model = model

        print(f'Trained model saved at: {save_file}')
        print(f'Final training accuracy: {accuracy:.4f}')

    def predict(self, img_path):
        if self.model is None:
            raise ValueError("Model not loaded or built.")
        if self.test_gen is None:
            self.prepare_generators()

        img = load_img(img_path, target_size=self.input_shape[:2])
        x = img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = self.model.predict(x)
        class_index = np.argmax(pred)
        class_name = self._map_generator_label_to_class_name(class_index)
        print(f"Predicted class: {class_name} (index: {class_index})")
        return class_index, class_name


    def get_confusion_matrix(self):
        if self.model is None:
            raise ValueError("Model not loaded!")
        
        self._prepare_test_gen()

        folder_to_gen_idx = self.test_gen.class_indices
        gen_idx_to_true_label = {v: int(k) for k, v in folder_to_gen_idx.items()}
        class_labels = [self.classes[gen_idx_to_true_label[idx]] for idx in range(len(gen_idx_to_true_label))]

        y_true = []
        y_pred = []

        steps = int(np.ceil(self.test_gen.samples / self.test_gen.batch_size))
        for i in range(steps):
            images, labels = next(self.test_gen)
            preds = self.model.predict(images)
            true_gen_idx = np.argmax(labels, axis=1)
            pred_gen_idx = np.argmax(preds, axis=1)
            true_class = [gen_idx_to_true_label[idx] for idx in true_gen_idx]
            pred_class = [gen_idx_to_true_label[idx] for idx in pred_gen_idx]
            y_true.extend(true_class)
            y_pred.extend(pred_class)

        plt.figure(figsize=(20, 20))
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical', text_kw={'fontsize': 5})
        plt.title('Confusion Matrix', fontsize=18)
        disp.ax_.set_xticklabels(class_labels, rotation=90, fontsize=8)
        disp.ax_.set_yticklabels(class_labels, fontsize=8)
        plt.show()

    def evaluate(self):
        if self.model is None:
            raise ValueError("Model not loaded!")
        self._prepare_test_gen()
        results = self.model.evaluate(self.test_gen)
        print('-'*20)
        print('Test loss:', results[0])
        print('Test accuracy:', results[1])
        print('-'*20)

    def _map_generator_label_to_class_name(self, label_idx: int) -> str | None:
    
        # Get folder-to-generator-index mapping (e.g. {'0': 0, '1': 1, ..., '42': 42})
        folder_to_gen_idx = self.test_gen.class_indices

        # Reverse: assigned_index -> folder_name
        gen_idx_to_folder_name = {idx: folder for folder, idx in folder_to_gen_idx.items()}

        # Get the folder_name (e.g. '7')
        folder_name = gen_idx_to_folder_name.get(label_idx, None)
        if folder_name is None:
            return "Unknown class"
        
        # Find corresponding class description
        try:
            class_int_label = int(folder_name)
            class_name = self.classes.get(class_int_label, folder_name)
        except ValueError:
            class_name = folder_name  # if folders aren't named as ints

        return class_name

if __name__ == '__main__':
    # Make sure these paths are correct for your system!
    net = CustomNet(base_path=r"C:\Users\JTWit\Documents\ece5831-2025-assignments\Final Project\Neural Network Training\Sign Images")
    model_path = r"C:\Users\JTWit\Documents\ece5831-2025-assignments\Final Project\Neural Network Training\network_models\neural_network(accuracy = 0.9588)(date = 2025-11-20).h5"
    net.load_model(model_path)
    net.evaluate()
    
    net.get_confusion_matrix()