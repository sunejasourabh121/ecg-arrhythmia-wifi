/* ESP32 dual-core DevKit + AD8232, raw ADC at nominal 250 Hz.
 * OUTPUT=34, LO+=26, LO-=27, supply=3V3, GND=GND.
 * HTTP runs in a separate task; bounded queue drops new samples on overload.
 * Measure timing/drop counters on hardware before reporting performance.
 * Configure the network below locally. Use only on a trusted demo LAN.
 */
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>
#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#else
const char* WIFI_SSID="YOUR_WIFI_SSID";
const char* WIFI_PASSWORD="YOUR_WIFI_PASSWORD";
#endif
const char* SERVER_URL="http://LAPTOP_LAN_IP:8000/ecg-data";
constexpr int ECG_PIN=34, PLUS_PIN=26, MINUS_PIN=27, LED_PIN=2;
constexpr uint32_t INTERVAL_US=4000;
constexpr size_t BATCH_SIZE=50;
struct Sample { uint32_t timestamp; uint16_t value; uint8_t plus, minus; };
QueueHandle_t samples;
uint32_t nextSample, droppedSamples=0, missedDeadlines=0;

void transmit(void*) {
  Sample batch[BATCH_SIZE];
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint32_t lastReconnect=millis();
  for (;;) {
    for (size_t i=0; i<BATCH_SIZE; ++i)
      xQueueReceive(samples, &batch[i], portMAX_DELAY);
    if (WiFi.status()!=WL_CONNECTED) {
      if (uint32_t(millis()-lastReconnect)>=10000) {
        WiFi.reconnect(); lastReconnect=millis();
      }
      Serial.println("Network unavailable: dropped 50 samples");
      continue;
    }
    String payload; payload.reserve(BATCH_SIZE*90); payload="[";
    for (size_t i=0; i<BATCH_SIZE; ++i) {
      if (i) payload+=",";
      payload+="{\"timestamp\":"+String(batch[i].timestamp);
      payload+=",\"value\":"+String(batch[i].value);
      payload+=",\"lead_off_plus\":"+String(batch[i].plus);
      payload+=",\"lead_off_minus\":"+String(batch[i].minus)+"}";
    }
    payload+="]";
    HTTPClient http;
    http.setConnectTimeout(1000); http.setTimeout(1000);
    if (http.begin(SERVER_URL)) {
      http.addHeader("Content-Type", "application/json");
      int code=http.POST(payload);
      if (code<200 || code>=300) Serial.printf("Batch lost: HTTP %d\n", code);
      http.end();
    } else Serial.println("Batch lost: invalid server URL");
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PLUS_PIN, INPUT); pinMode(MINUS_PIN, INPUT); pinMode(LED_PIN, OUTPUT);
  analogReadResolution(12); analogSetPinAttenuation(ECG_PIN, ADC_11db);
  samples=xQueueCreate(500, sizeof(Sample));
  if (!samples || xTaskCreatePinnedToCore(transmit,"ecg_http",8192,nullptr,1,nullptr,0)!=pdPASS) {
    Serial.println("Queue/task allocation failed; acquisition halted");
    while (true) delay(1000);
  }
  nextSample=micros()+INTERVAL_US;
}
void loop() {
  uint32_t now=micros();
  if (int32_t(now-nextSample)<0) return;
  nextSample+=INTERVAL_US;
  if (int32_t(now-nextSample)>=0) {
    missedDeadlines += uint32_t(now-nextSample)/INTERVAL_US+1;
    nextSample=now+INTERVAL_US;
  }
  Sample sample={millis(), (uint16_t)analogRead(ECG_PIN),
    (uint8_t)digitalRead(PLUS_PIN), (uint8_t)digitalRead(MINUS_PIN)};
  digitalWrite(LED_PIN, sample.plus || sample.minus);
  if (xQueueSend(samples,&sample,0)!=pdTRUE) ++droppedSamples;
  // Diagnostics originate only from acquisition task; HTTP task reports network failures.
  static uint32_t lastReport=0;
  if (uint32_t(millis()-lastReport)>=5000) {
    lastReport=millis();
    Serial.printf("queue_drops=%lu missed_deadlines=%lu\n",
      (unsigned long)droppedSamples,(unsigned long)missedDeadlines);
  }
}
