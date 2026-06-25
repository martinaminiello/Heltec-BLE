#include <Arduino.h>
#include <Wire.h>
#include <U8g2lib.h>
#include <tflm_esp32.h>
#include <eloquent_tinyml.h>
#include "model_data.h"
#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEServer.h>
#include <BLE2902.h>

// ─── BLE UUIDs ────────────────────────────────────────────
#define SERVICE_UUID        "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define CHARACTERISTIC_UUID "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define HR_SERVICE_UUID     "0000180D-0000-1000-8000-00805f9b34fb"
#define HR_CHAR_UUID        "00002A37-0000-1000-8000-00805f9b34fb"
#define ECG_RAW_UUID        "beb5483e-36e1-4688-b7f5-ea07361b26a9"

// ─── PIN ──────────────────────────────────────────────────
#define ECG_ANALOG_PIN  4
#define LO_MINUS_PIN    5
#define LO_PLUS_PIN     6
#define BUTTON_PIN      0
#define OLED_SDA        17
#define OLED_SCL        18
#define OLED_RST        21

// ─── BUFFER ───────────────────────────────────────────────
#define BUFFER_SIZE   300
#define N_INPUTS      319
#define N_OUTPUTS     2
#define ARENA_KB      80
#define ARENA_BYTES   (ARENA_KB * 1024)

#define FS_REAL       360
#define PRE_SECONDS   5
#define POST_SECONDS  5
#define PRE_SAMPLES   (FS_REAL * PRE_SECONDS)
#define POST_SAMPLES  (FS_REAL * POST_SECONDS)
#define ANOMALY_TOTAL (PRE_SAMPLES + POST_SAMPLES)

// ─── GLOBALS ──────────────────────────────────────────────
using Eloquent::TF::Sequential;
Sequential<20, ARENA_BYTES> tf;

BLECharacteristic *pCharacteristic    = NULL;
BLECharacteristic *pHRCharacteristic  = NULL;
BLECharacteristic *pRawCharacteristic = NULL;
BLEServer         *pServer            = NULL;
volatile bool deviceConnected = false;

// Display — IDENTICO alla versione che funzionava
U8G2_SSD1306_128X64_NONAME_F_HW_I2C u8g2(U8G2_R0, OLED_RST, OLED_SCL, OLED_SDA);
int waveBuffer[128];
int writeIndex = 0;

// ECG
float ecgBuffer[BUFFER_SIZE];
int   bufferIndex = 0;
unsigned long lastSampling = 0;
const unsigned long samplingInterval = 2778;

// Heap buffers anomalia
static float *ringBuffer    = NULL;
static int    ringHead      = 0;
static float *anomalyBuffer = NULL;
static int    anomalyIndex  = 0;
static bool   capturingPost = false;
static bool   anomalyReady  = false;

// Task
TaskHandle_t inferenzaTask = NULL;
TaskHandle_t bleSendTask   = NULL;
volatile bool inferenzaInCorso = false;
float inputSnapshot[N_INPUTS];

// Risultato AI per display (aggiornato dal task)
volatile float lastProb   = 0.0f;
volatile bool  lastIsAnom = false;
volatile bool  newResult  = false;

// ─── WAVELET ──────────────────────────────────────────────
static const float DB4_LO[8] = {
   0.23037781f,  0.71484657f,  0.63088076f, -0.02798376f,
  -0.18703481f,  0.03084138f,  0.03288301f, -0.01059740f
};
static const float DB4_HI[8] = {
   0.01059740f,  0.03288301f, -0.03084138f, -0.18703481f,
   0.02798376f,  0.63088076f, -0.71484657f,  0.23037781f
};
static const int   FILT_LEN = 8;
static const int   LEVEL    = 5;
static const float WAV_W[6] = {0.159f,0.460f,0.575f,0.788f,0.776f,0.315f};

static float reflectGet(const float* sig, int len, int idx) {
  if (idx >= 0 && idx < len) return sig[idx];
  if (idx < 0) { idx=-idx; if(idx>=len)idx=len-1; return sig[idx]; }
  idx=2*len-2-idx; if(idx<0)idx=0; return sig[idx];
}
static int dwtLevel(const float* in, int inLen, float* cA, float* cD) {
  int outLen=(inLen+1)/2;
  for(int n=0;n<outLen;n++){
    float sumA=0,sumD=0;
    for(int k=0;k<FILT_LEN;k++){
      float s=reflectGet(in,inLen,2*n-k+(FILT_LEN/2-1));
      sumA+=DB4_LO[k]*s; sumD+=DB4_HI[k]*s;
    }
    cA[n]=sumA; cD[n]=sumD;
  }
  return outLen;
}
static void meanVar(const float* v,int n,float& mean2,float& var){
  float sum=0,sum2=0;
  for(int i=0;i<n;i++){sum+=v[i];sum2+=v[i]*v[i];}
  float m=sum/n; mean2=sum2/n;
  float m2=0; for(int i=0;i<n;i++)m2+=(v[i]-m)*(v[i]-m); var=m2/n;
}
static void computeWaveletFeatures(const float* ecg,int ecgLen,float* wav_feats){
  static float buf0[300],buf1[300],cD[LEVEL][300];
  int cD_len[LEVEL];
  memcpy(buf0,ecg,ecgLen*sizeof(float));
  int curLen=ecgLen;
  for(int lv=0;lv<LEVEL;lv++){
    int outLen=dwtLevel(buf0,curLen,buf1,cD[lv]);
    cD_len[lv]=outLen; memcpy(buf0,buf1,outLen*sizeof(float)); curLen=outLen;
  }
  float m2,vr;
  meanVar(buf0,curLen,m2,vr); wav_feats[0]=WAV_W[0]*m2; wav_feats[1]=WAV_W[0]*vr;
  for(int lv=LEVEL-1;lv>=0;lv--){
    int fi=LEVEL-lv; meanVar(cD[lv],cD_len[lv],m2,vr);
    wav_feats[fi*2]=WAV_W[fi]*m2; wav_feats[fi*2+1]=WAV_W[fi]*vr;
  }
}

// ─── RR ───────────────────────────────────────────────────
const float rr_mu[7]  = {0.31610009f,1.02789676f,0.30131691f,
                          0.04967773f,0.37692913f,7.42008733f,0.80634701f};
const float rr_std[7] = {0.10393605f,0.13668924f,0.09733908f,
                          0.09919710f,0.13145446f,1.54825389f,0.16429057f};
float normaRR(float v,int i){return (v-rr_mu[i])/rr_std[i];}

static void zscoreNorm(const float* buf,int len,float* out){
  float mean=0; for(int i=0;i<len;i++)mean+=buf[i]; mean/=len;
  float std=0; for(int i=0;i<len;i++)std+=(buf[i]-mean)*(buf[i]-mean);
  std=sqrtf(std/len+1e-8f); for(int i=0;i<len;i++)out[i]=(buf[i]-mean)/std;
}

// ─── ANOMALIA ─────────────────────────────────────────────
void anomalyCapture(){
  if(capturingPost||anomalyReady)return;
  for(int i=0;i<PRE_SAMPLES;i++)
    anomalyBuffer[i]=ringBuffer[(ringHead+i)%PRE_SAMPLES];
  anomalyIndex=PRE_SAMPLES; capturingPost=true;
  Serial.println("Anomaly capture started");
}

void sendAnomalyBLE(){
  if(!deviceConnected||!anomalyReady)return;
  float* norm=(float*)malloc(sizeof(float)*ANOMALY_TOTAL);
  if(!norm)return;
  zscoreNorm(anomalyBuffer,ANOMALY_TOTAL,norm);
  char hdr[32]; snprintf(hdr,sizeof(hdr),"ANOM:%d",ANOMALY_TOTAL);
  pCharacteristic->setValue(hdr); pCharacteristic->notify(); delay(50);
  const int FPP=5; uint8_t pkt[FPP*4];
  for(int i=0;i<ANOMALY_TOTAL;i+=FPP){
    int c=min(FPP,ANOMALY_TOTAL-i);
    for(int j=0;j<c;j++)memcpy(pkt+j*4,&norm[i+j],4);
    pRawCharacteristic->setValue(pkt,c*4); pRawCharacteristic->notify(); delay(20);
  }
  pCharacteristic->setValue("ANOM_END"); pCharacteristic->notify();
  anomalyReady=false; free(norm); Serial.println("Anomaly sent");
}

// ─── BLE CALLBACKS ────────────────────────────────────────
class MyServerCallbacks : public BLEServerCallbacks {
public:
  void onConnect(BLEServer*)    { deviceConnected=true;  Serial.println("BLE connected"); }
  void onDisconnect(BLEServer*) { deviceConnected=false; Serial.println("BLE disconnected"); BLEDevice::startAdvertising(); }
};

// ─── TASK INFERENZA ───────────────────────────────────────
void taskInferenza(void* param){
  for(;;){
    ulTaskNotifyTake(pdTRUE,portMAX_DELAY);
    inferenzaInCorso=true;
    const float THRESHOLD=0.61f;
    float wav_feats[12];
    computeWaveletFeatures(inputSnapshot,300,wav_feats);
    for(int i=0;i<12;i++)inputSnapshot[307+i]=wav_feats[i];
    if(tf.predict(inputSnapshot).isOk()){
      float e0=expf(tf.output(0)),e1=expf(tf.output(1));
      float prob=e1/(e0+e1); bool isAnom=prob>THRESHOLD;
      lastProb=prob; lastIsAnom=isAnom; newResult=true;
      if(deviceConnected){ pCharacteristic->setValue(isAnom?"A":"N"); pCharacteristic->notify(); }
      Serial.printf("prob=%.4f  %s\n",prob,isAnom?"ANOMALIA":"NORMALE");
      if(isAnom)anomalyCapture();
    }
    inferenzaInCorso=false;
  }
}
void taskBleSend(void* param){
  for(;;){ ulTaskNotifyTake(pdTRUE,portMAX_DELAY); if(anomalyReady)sendAnomalyBLE(); }
}

// ─── SETUP ────────────────────────────────────────────────
void setup(){
  Serial.begin(115200);

  // Vext — IDENTICO alla versione che funzionava
  pinMode(Vext,OUTPUT);
  digitalWrite(Vext,LOW);
  delay(100);

  // Pin ECG
  pinMode(LO_MINUS_PIN,INPUT_PULLUP);
  pinMode(LO_PLUS_PIN, INPUT_PULLUP);
  analogSetAttenuation(ADC_11db);
  pinMode(BUTTON_PIN,INPUT_PULLUP);

  // Display — IDENTICO alla versione che funzionava
  u8g2.begin();
  u8g2.clearDisplay();
  u8g2.setContrast(255);
  for(int i=0;i<128;i++) waveBuffer[i]=32;

  // BLE
  BLEDevice::init("Heltec32v4");
  pServer=BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());
  BLEService *pService=pServer->createService(SERVICE_UUID);
  pCharacteristic=pService->createCharacteristic(
      CHARACTERISTIC_UUID,
      BLECharacteristic::PROPERTY_READ|
      BLECharacteristic::PROPERTY_WRITE|
      BLECharacteristic::PROPERTY_NOTIFY);
  pCharacteristic->addDescriptor(new BLE2902());
  pCharacteristic->setValue("ECG ready");
  pRawCharacteristic=pService->createCharacteristic(
      ECG_RAW_UUID,BLECharacteristic::PROPERTY_NOTIFY);
  pRawCharacteristic->addDescriptor(new BLE2902());
  pService->start();
  BLEService *pHRService=pServer->createService(HR_SERVICE_UUID);
  pHRCharacteristic=pHRService->createCharacteristic(
      HR_CHAR_UUID,BLECharacteristic::PROPERTY_NOTIFY);
  pHRCharacteristic->addDescriptor(new BLE2902());
  pHRService->start();
  BLEDevice::getAdvertising()->addServiceUUID(SERVICE_UUID);
  BLEDevice::getAdvertising()->addServiceUUID(HR_SERVICE_UUID);
  BLEDevice::getAdvertising()->setScanResponse(true);
  BLEDevice::startAdvertising();

  // Heap
  ringBuffer=(float*)malloc(sizeof(float)*PRE_SAMPLES);
  anomalyBuffer=(float*)malloc(sizeof(float)*ANOMALY_TOTAL);
  if(!ringBuffer||!anomalyBuffer) Serial.println("malloc failed");

  // TFLite
  tf.setNumInputs(N_INPUTS); tf.setNumOutputs(N_OUTPUTS);
  tf.resolver.AddFullyConnected(); tf.resolver.AddSoftmax();
  tf.resolver.AddReshape();    tf.resolver.AddExpandDims();
  tf.resolver.AddConv2D();     tf.resolver.AddTranspose();
  tf.resolver.AddTransposeConv(); tf.resolver.AddShape();
  tf.resolver.AddSplit();      tf.resolver.AddGather();
  tf.resolver.AddAdd();        tf.resolver.AddPad();
  tf.resolver.AddBatchMatMul(); tf.resolver.AddMul();
  tf.resolver.AddSum();        tf.resolver.AddConcatenation();
  tf.resolver.AddRelu();
  if(!tf.begin(ecg_onnx2tf_out_ecg_static_float32_tflite).isOk()){
    Serial.println("Errore modello"); while(1);
  }
  Serial.println("Modello OK");

  xTaskCreatePinnedToCore(taskInferenza,"TaskInferenza",8192,NULL,1,&inferenzaTask,0);
  xTaskCreatePinnedToCore(taskBleSend,  "TaskBleSend",  8192,NULL,1,&bleSendTask,  0);
  lastSampling=micros();
}

// ─── LOOP — display IDENTICO alla versione che funzionava ─
void loop(){
  // ── Leggi sensore ─────────────────────────────────────
  int currentSample;
  if(digitalRead(LO_MINUS_PIN)==1||digitalRead(LO_PLUS_PIN)==1)
    currentSample=2048;
  else
    currentSample=analogRead(ECG_ANALOG_PIN);

  Serial.println(currentSample);

  // ── Display — IDENTICO alla versione che funzionava ───
  int yPixel=map(currentSample,0,4095,62,2);
  yPixel=constrain(yPixel,2,62);
  waveBuffer[writeIndex]=yPixel;
  writeIndex=(writeIndex+1)%128;

  u8g2.clearBuffer();

  if(digitalRead(LO_MINUS_PIN)==1||digitalRead(LO_PLUS_PIN)==1){
    u8g2.setFont(u8g2_font_6x10_tf);
    u8g2.drawStr(25,12,"CONTROLLA PAD");
  }

  // Riga stato AI (aggiunta sopra la curva, non tocca la curva)
  if(newResult){
    u8g2.setFont(u8g2_font_5x7_tf);
    char buf[20];
    snprintf(buf,sizeof(buf),"%s %.2f",lastIsAnom?"ANOM":"OK",lastProb);
    u8g2.drawStr(0,8,buf);
  }

  // Curva ECG — IDENTICA alla versione che funzionava
  for(int x=0;x<127;x++){
    int i1=(writeIndex+x)%128;
    int i2=(writeIndex+x+1)%128;
    u8g2.drawLine(x,waveBuffer[i1],x+1,waveBuffer[i2]);
  }

  u8g2.sendBuffer();
  delay(8);

  // ── Campionamento 360Hz ───────────────────────────────
  if(micros()-lastSampling>=samplingInterval){
    lastSampling=micros();

    if(currentSample==0||currentSample==4095)
      currentSample=(bufferIndex>0)?(int)ecgBuffer[bufferIndex-1]:2048;

    if(ringBuffer){ ringBuffer[ringHead]=(float)currentSample; ringHead=(ringHead+1)%PRE_SAMPLES; }
    if(capturingPost&&anomalyBuffer&&anomalyIndex<ANOMALY_TOTAL){
      anomalyBuffer[anomalyIndex++]=(float)currentSample;
      if(anomalyIndex>=ANOMALY_TOTAL){ anomalyReady=true; capturingPost=false; }
    }

    // Trigger R-peak
    static float preBuffer[150]={0};
    static int   preIndex=0;
    static bool  triggered=false;
    static int   recordPos=0;
    static unsigned long lastPeakTime=0;
    static float rr_intervals[4]={1.0f,1.0f,1.0f,1.0f};
    const  int   triggerThreshold=2500;
    const  unsigned long minPeakMs=250;

    if(!triggered){ preBuffer[preIndex]=(float)currentSample; preIndex=(preIndex+1)%150; }

    if(!triggered&&currentSample>triggerThreshold&&(millis()-lastPeakTime)>minPeakMs){
      unsigned long now=millis();
      float rr_s=(lastPeakTime!=0)?(now-lastPeakTime)/1000.0f:0.0f;
      lastPeakTime=now;
      rr_intervals[0]=rr_intervals[1]; rr_intervals[1]=rr_intervals[2];
      rr_intervals[2]=rr_intervals[3]; rr_intervals[3]=(rr_s>0)?rr_s:rr_intervals[3];
      int src=preIndex;
      for(int i=0;i<150;i++){ ecgBuffer[i]=preBuffer[src]; src=(src+1)%150; }
      ecgBuffer[150]=(float)currentSample; recordPos=151; triggered=true;

    } else if(triggered){
      if(recordPos<BUFFER_SIZE) ecgBuffer[recordPos++]=(float)currentSample;
      if(recordPos>=BUFFER_SIZE){
        triggered=false; preIndex=0;
        if(!inferenzaInCorso&&inferenzaTask){
          float s=0; for(int i=0;i<BUFFER_SIZE;i++)s+=ecgBuffer[i]; float m=s/BUFFER_SIZE;
          float sq=0; for(int i=0;i<BUFFER_SIZE;i++){float d=ecgBuffer[i]-m;sq+=d*d;}
          float dev=sqrtf(sq/BUFFER_SIZE)+1e-8f;
          for(int i=0;i<BUFFER_SIZE;i++)inputSnapshot[i]=(ecgBuffer[i]-m)/dev;
          float vr[7]={0};
          vr[0]=rr_intervals[3]; vr[1]=rr_intervals[2];
          vr[2]=rr_intervals[1]; vr[3]=rr_intervals[0];
          const int qs=125,qe=175,ql=50;
          float qmax=-1e6f,qmin=1e6f;
          for(int i=qs;i<qe;i++){if(inputSnapshot[i]>qmax)qmax=inputSnapshot[i];if(inputSnapshot[i]<qmin)qmin=inputSnapshot[i];}
          float qa=qmax-qmin,thr=qmin+0.3f*qa; int cnt=0;
          for(int i=qs;i<qe;i++)if(inputSnapshot[i]>thr)cnt++;
          vr[4]=(float)cnt/ql; vr[5]=qa;
          float lsq=0,rsq=0;
          for(int i=0;i<ql/2;i++){float vl=inputSnapshot[qs+i],vri=inputSnapshot[qs+ql/2+i];lsq+=vl*vl;rsq+=vri*vri;}
          vr[6]=fminf((lsq/(ql/2))/(rsq/(ql/2)+1e-8f),5.0f);
          for(int i=0;i<7;i++)inputSnapshot[BUFFER_SIZE+i]=normaRR(vr[i],i);
          xTaskNotifyGive(inferenzaTask);
        }
      }
    }

    if(anomalyReady&&deviceConnected&&bleSendTask) xTaskNotifyGive(bleSendTask);

    static int btnPrev=HIGH;
    int btn=digitalRead(BUTTON_PIN);
    if(btnPrev==HIGH&&btn==LOW) anomalyCapture();
    btnPrev=btn;
  }
}