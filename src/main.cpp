#include <Arduino.h>
#include <tflm_esp32.h>
#include <eloquent_tinyml.h>
#include "model_data.h"
#include <Wire.h>
#include <U8g2lib.h>
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEServer.h>
#include <BLE2902.h>

#define SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define CHARACTERISTIC_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"


//HEART RATE 
#define HR_SERVICE_UUID "0000180D-0000-1000-8000-00805f9b34fb"
#define HR_CHAR_UUID    "00002A37-0000-1000-8000-00805f9b34fb"



#define VEXT_PIN      36 


//#define GND_PIN GND
//#define 3V3_PIN 3V3 alimentano e basta, non vanno inseriti
#define ECG_OUTPUT 1
#define LO_MINUS 2
#define LO_PLUS 3

#define BUFFER_SIZE 300
float ecgBuffer[BUFFER_SIZE];
int bufferIndex = 0;
bool bufferPronto = false;
unsigned long ultimoCampionamento = 0;
const unsigned long intervalloCampionamento = 2778;

BLECharacteristic *pHRCharacteristic;

// If set to 1, suppress all non-numeric serial logs so the Serial Plotter
// receives only numeric sample lines. Set to 0 to re-enable debug logs.
#ifndef SERIAL_PLOTTER_MODE
#define SERIAL_PLOTTER_MODE 0
#endif

#if SERIAL_PLOTTER_MODE
#define LOG(x)       do {} while(0)
#define LOGF(...)    do {} while(0)
#else
#define LOG(x)       Serial.println(x)
#define LOGF(...)    Serial.printf(__VA_ARGS__)
#endif


// 3 input: ecg(300) + rr(7) + wav(12) = 319 
// output: 2 logits N A
#define N_INPUTS  319
#define N_OUTPUTS 2

#define ARENA_KB  80
#define ARENA_BYTES (ARENA_KB * 1024)

using Eloquent::TF::Sequential;
Sequential<20, ARENA_BYTES> tf;

BLECharacteristic *pCharacteristic;
volatile bool deviceConnected = false;
BLEServer *pServer;

// ─── db4 filtri (coefficienti standard) ───────────────────
// mode='reflect' come in Python
static const float DB4_LO[8] = {
   0.23037781f,  0.71484657f,  0.63088076f, -0.02798376f,
  -0.18703481f,  0.03084138f,  0.03288301f, -0.01059740f
};
static const float DB4_HI[8] = {
   0.01059740f,  0.03288301f, -0.03084138f, -0.18703481f,
   0.02798376f,  0.63088076f, -0.71484657f,  0.23037781f
};
static const int FILT_LEN = 8;
static const int LEVEL    = 5;

// Pesi wavelet appresi (da ecg_metadata.json → wav_weights)
static const float WAV_W[6] = {0.159f, 0.460f, 0.575f, 0.788f, 0.776f, 0.315f};

// ─── reflect padding ──────────────────────────────────────
// Estende il segnale specchiandolo ai bordi (identico a pywt mode='reflect')
static float reflectGet(const float* sig, int len, int idx) {
  if (idx >= 0 && idx < len) return sig[idx];
  if (idx < 0) {
    idx = -idx;                          // rifletti a sinistra
    if (idx >= len) idx = len - 1;
    return sig[idx];
  }
  // idx >= len: rifletti a destra
  idx = 2 * len - 2 - idx;
  if (idx < 0) idx = 0;
  return sig[idx];
}

// ─── Un livello di DWT ────────────────────────────────────
// Scrive i coefficienti di approssimazione (cA) e dettaglio (cD)
// outLen = ceil(inLen / 2)
static int dwtLevel(const float* in, int inLen,
                     float* cA, float* cD) {
  int outLen = (inLen + 1) / 2;
  for (int n = 0; n < outLen; n++) {
    float sumA = 0, sumD = 0;
    for (int k = 0; k < FILT_LEN; k++) {
      int idx = 2 * n - k + (FILT_LEN / 2 - 1);   // allineamento convenzionale pywt
      float s = reflectGet(in, inLen, idx);
      sumA += DB4_LO[k] * s;
      sumD += DB4_HI[k] * s;
    }
    cA[n] = sumA;
    cD[n] = sumD;
  }
  return outLen;
}

// ─── Calcola mean² e var su un array ──────────────────────
static void meanVar(const float* v, int n, float& mean2, float& var) {
  float sum = 0, sum2 = 0;
  for (int i = 0; i < n; i++) { sum += v[i]; sum2 += v[i] * v[i]; }
  float m  = sum / n;
  mean2    = sum2 / n;                  // E[x²]
  float m2 = 0;
  for (int i = 0; i < n; i++) m2 += (v[i] - m) * (v[i] - m);
  var = m2 / n;                         // varianza (numpy usa ddof=0)
}

// ─── DWT a 5 livelli → 12 feature ────────────────────────
// wav_feats[j*2]   = w[j] * mean²(coeffs[j])
// wav_feats[j*2+1] = w[j] * var(coeffs[j])
// Ordine livelli: cA5, cD5, cD4, cD3, cD2, cD1  (come pywt.wavedec)
static void computeWaveletFeatures(const float* ecg, int ecgLen,
                                    float* wav_feats) {
  // Buffer temporanei (dimensione massima = ecgLen)
  static float buf0[300], buf1[300], buf2[300];

  // Livello corrente di approssimazione
  memcpy(buf0, ecg, ecgLen * sizeof(float));
  int curLen = ecgLen;

  // Salviamo i cD per ogni livello (dal più fine al più grossolano)
  static float cD[LEVEL][300];
  int cD_len[LEVEL];

  for (int lv = 0; lv < LEVEL; lv++) {
    int outLen = dwtLevel(buf0, curLen, buf1, cD[lv]);
    cD_len[lv] = outLen;
    memcpy(buf0, buf1, outLen * sizeof(float));
    curLen = outLen;
  }
  // buf0 ora contiene cA5, curLen = len(cA5)

  // Costruisci le feature nell'ordine pywt: [cA5, cD5, cD4, cD3, cD2, cD1]
  // → indice 0 = cA5 (livello 0 nel nostro array), poi cD dal livello 4 al 0
  float m2, vr;

  // cA5
  meanVar(buf0, curLen, m2, vr);
  wav_feats[0] = WAV_W[0] * m2;
  wav_feats[1] = WAV_W[0] * vr;

  // cD5..cD1 (LEVEL-1 downto 0)
  for (int lv = LEVEL - 1; lv >= 0; lv--) {
    int fi = (LEVEL - lv);              // indice feature: 1..5
    meanVar(cD[lv], cD_len[lv], m2, vr);
    wav_feats[fi * 2]     = WAV_W[fi] * m2;
    wav_feats[fi * 2 + 1] = WAV_W[fi] * vr;
  }
}

class MyServerCallbacks : public BLEServerCallbacks {
public:
  void onConnect(BLEServer* pServer)    { deviceConnected = true;  LOG("BLE: client connesso"); }
  void onDisconnect(BLEServer* pServer) { deviceConnected = false; LOG("BLE: client disconnesso"); }
};
const float rr_mu[7] = {0.31610009, 1.02789676, 0.30131691, 0.04967773, 0.37692913, 7.42008733, 0.80634701};
const float rr_std[7] = {0.10393605, 0.13668924, 0.09733908, 0.09919710, 0.13145446, 1.54825389, 0.16429057};
float normalizzaRR(float valore, int indice) {
  return (valore - rr_mu[indice]) / rr_std[indice];
}

// ─── Task inferenza sul Core 0 (il loop() gira sul Core 1) ───
TaskHandle_t inferenzaTask = NULL;
volatile bool inferenzaInCorso = false;
float inputSnapshot[319];  // copia del buffer per l'inferenza

void taskInferenza(void* param) {
  for (;;) {
    // Attende il segnale senza bloccare il core 1
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    
    inferenzaInCorso = true;

    const float THRESHOLD = 0.61165261f;

    // Wavelet sul snapshot (già copiato prima del notify)
    float wav_feats[12];
    computeWaveletFeatures(inputSnapshot, 300, wav_feats);
    for (int i = 0; i < 12; i++)
      inputSnapshot[307 + i] = wav_feats[i];

    if (tf.predict(inputSnapshot).isOk()) {
      float e0 = expf(tf.output(0));
      float e1 = expf(tf.output(1));
      float prob = e1 / (e0 + e1);

      if (deviceConnected) {
        pCharacteristic->setValue(prob >= THRESHOLD ? "A" : "N");
        pCharacteristic->notify();
      }
        LOGF("prob=%.4f  %s\n", prob, prob >= THRESHOLD ? "ANOMALIA" : "NORMALE");
        LOG(String("STATO: ") + String(prob >= THRESHOLD ? "ANOMALIA" : "NORMALE"));
    }

    inferenzaInCorso = false;
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);



  // BLE
  BLEDevice::init("Heltec32v4");
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());
  BLEService *pService = pServer->createService(SERVICE_UUID);
  pCharacteristic = pService->createCharacteristic(
      CHARACTERISTIC_UUID,
      BLECharacteristic::PROPERTY_READ  |
      BLECharacteristic::PROPERTY_WRITE |
      BLECharacteristic::PROPERTY_NOTIFY
  );
  pCharacteristic->addDescriptor(new BLE2902());
  pCharacteristic->setValue("ECG ready");
  pService->start();

  BLEService *pHRService = pServer->createService(HR_SERVICE_UUID);
  pHRCharacteristic = pHRService->createCharacteristic(
      HR_CHAR_UUID, BLECharacteristic::PROPERTY_NOTIFY);
  pHRCharacteristic->addDescriptor(new BLE2902());
  pHRService->start();

  BLEDevice::getAdvertising()->addServiceUUID(SERVICE_UUID);
  BLEDevice::getAdvertising()->addServiceUUID(HR_SERVICE_UUID);
  BLEDevice::getAdvertising()->setScanResponse(true);
  BLEDevice::startAdvertising();


  // TFLite
  tf.setNumInputs(N_INPUTS);
  tf.setNumOutputs(N_OUTPUTS);
  tf.resolver.AddFullyConnected();
  tf.resolver.AddSoftmax();
  tf.resolver.AddReshape();
  tf.resolver.AddExpandDims();
  tf.resolver.AddConv2D();
  tf.resolver.AddTranspose();
  tf.resolver.AddTransposeConv();
  tf.resolver.AddShape();
  tf.resolver.AddSplit();
  tf.resolver.AddGather();
  tf.resolver.AddAdd();
  tf.resolver.AddPad();
  tf.resolver.AddBatchMatMul();
  tf.resolver.AddMul();
  tf.resolver.AddSum();
  tf.resolver.AddConcatenation();
  tf.resolver.AddRelu();

  if (!tf.begin(ecg_onnx2tf_out_ecg_static_float32_tflite).isOk()) {
    LOG("Errore modello: " + tf.exception.toString());
    while(1);
  }


  LOG("Modello OK");
  xTaskCreatePinnedToCore(
    taskInferenza,     // Nome della funzione del task
    "TaskInferenza",   // Nome mnemonico per il sistema
    8192,              // Dimensione dello Stack (8KB per dare spazio a TF Lite)
    NULL,              // Parametri da passare al task
    1,                 // Priorità del task
    &inferenzaTask,    // Puntatore al Task Handle
    0                  // <--- PINNED TO CORE 0 (Gira sul nucleo opposto al loop)
  );

  ultimoCampionamento = micros(); 

}



void loop() {
  static int contatoreStampa = 0;

  // ─── Campionamento a 360Hz — NON viene mai bloccato ───
  if (micros() - ultimoCampionamento >= intervalloCampionamento) {
    ultimoCampionamento = micros();

    int valoreGrezzo = analogRead(ECG_OUTPUT);

    // Lead-off check
    if (valoreGrezzo == 0 || valoreGrezzo == 4095) {
      valoreGrezzo = (bufferIndex > 0)
        ? (int)(ecgBuffer[bufferIndex-1] * 2048.0f + 2048.0f)
        : 2048;
    }

    float letturaCorrente = (valoreGrezzo - 2048.0f) / 2048.0f;

    contatoreStampa++;
    if (contatoreStampa >= 14) {
      Serial.println(valoreGrezzo);
      contatoreStampa = 0;
    }

    ecgBuffer[bufferIndex] = letturaCorrente;
    bufferIndex++;

    if (bufferIndex >= BUFFER_SIZE) {
      bufferIndex = 0;

      // Lancia inferenza SOLO se il task precedente è finito
      if (!inferenzaInCorso && inferenzaTask != NULL) {
        // Copia buffer + RR nel snapshot (veloce, non blocca)
        memcpy(inputSnapshot, ecgBuffer, 300 * sizeof(float));
        float valori_rr[7] = {0.3f, 1.0f, 0.3f, 0.05f, 0.37f, 7.4f, 0.8f};
        for (int i = 0; i < 7; i++)
          inputSnapshot[300 + i] = normalizzaRR(valori_rr[i], i);
        // wav_feats calcolate nel task, non qui

        // Sveglia il task inferenza
        xTaskNotifyGive(inferenzaTask);
      }

      if (!deviceConnected)
        BLEDevice::startAdvertising();
    }
  }
}