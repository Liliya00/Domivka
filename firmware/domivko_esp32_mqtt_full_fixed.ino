#include <WiFi.h>
#include <PubSubClient.h>
#include <Adafruit_NeoPixel.h>
#include <TFT_eSPI.h>
#include <SPI.h>
#include <string.h>

const char* WIFI_SSID = "";
const char* WIFI_PASSWORD = "";
const char* MQTT_HOST = "";  // IP
const uint16_t MQTT_PORT = 1883;
const char* MQTT_USER = "";
const char* MQTT_PASSWORD = "";

#define LED_PIN 13
#define FAN_PIN 32
constexpr uint8_t LED_COUNT = 1;
constexpr uint8_t FAN_ON_LEVEL = LOW;     
constexpr uint8_t FAN_OFF_LEVEL = HIGH;   


#if (defined(TFT_MOSI) && (TFT_MOSI == LED_PIN || TFT_MOSI == FAN_PIN)) || \
    (defined(TFT_MISO) && (TFT_MISO == LED_PIN || TFT_MISO == FAN_PIN)) || \
    (defined(TFT_SCLK) && (TFT_SCLK == LED_PIN || TFT_SCLK == FAN_PIN)) || \
    (defined(TFT_CS)   && (TFT_CS == LED_PIN || TFT_CS == FAN_PIN)) || \
    (defined(TFT_DC)   && (TFT_DC == LED_PIN || TFT_DC == FAN_PIN)) || \
    (defined(TFT_RST)  && (TFT_RST == LED_PIN || TFT_RST == FAN_PIN)) || \
    (defined(TFT_BL)   && (TFT_BL == LED_PIN || TFT_BL == FAN_PIN))
  #error "TFT_eSPI shares GPIO 13 (LED) or 32 (fan). Check active TFT setup and wiring."
#endif

const char* CLIENT_ID = "domivko_esp32_main";
const char* AVAIL = "domivko/esp32/status";
const char* LED_SET = "domivko/esp32/led/set";
const char* LED_STATE = "domivko/esp32/led/state";
const char* FAN_SET = "domivko/esp32/fan/set";
const char* FAN_STATE = "domivko/esp32/fan/state";
const char* TFT_SET = "domivko/esp32/tft/set";
const char* TFT_STATE = "domivko/esp32/tft/state";
const char* DISC_LED = "homeassistant/light/domivko_esp32_led/config";
const char* DISC_FAN = "homeassistant/fan/domivko_esp32_fan/config";
const char* DISC_TFT = "homeassistant/text/domivko_esp32_tft/config";

WiFiClient socketClient;
PubSubClient mqtt(socketClient);
Adafruit_NeoPixel pixel(LED_COUNT, LED_PIN, NEO_GRB + NEO_KHZ800);
TFT_eSPI tft;
bool ledOn = false;
bool fanOn = false;
char tftText[41] = "Ready";
unsigned long lastWifiAttempt = 0;
unsigned long lastMQTTAttempt = 0;

void publishState(const char* topic, const char* state) {
  if (mqtt.connected()) mqtt.publish(topic, state, true);
}

void renderTFT() {
  const int w = tft.width();
  const int h = tft.height();
  tft.fillScreen(TFT_BLACK);
  tft.setTextDatum(TL_DATUM);
  tft.setTextColor(TFT_CYAN, TFT_BLACK);
  tft.drawString("DOMIVKO", 3, 3, 2);
  tft.setTextColor(TFT_WHITE, TFT_BLACK);
  tft.drawString(ledOn ? "LED ON" : "LED OFF", 3, 23, 1);
  tft.drawString(fanOn ? "FAN ON" : "FAN OFF", 3, 36, 1);
  tft.setTextColor(TFT_YELLOW, TFT_BLACK);
  tft.drawString(tftText, 3, 51, 1);
  Serial.printf("TFT draw attempted: %dx%d, text=%s\n", w, h, tftText);
}

void setLight(bool on) {
  ledOn = on;
  pixel.setPixelColor(0, on ? pixel.Color(80, 80, 80) : 0);
  pixel.show();
  publishState(LED_STATE, on ? "ON" : "OFF");
  renderTFT();
  Serial.printf("LED applied: %s\n", on ? "ON" : "OFF");
}

void setFan(bool on) {
  digitalWrite(FAN_PIN, on ? FAN_ON_LEVEL : FAN_OFF_LEVEL);
  fanOn = on;
  publishState(FAN_STATE, on ? "ON" : "OFF");
  renderTFT();
  Serial.printf("FAN applied: %s; GPIO32=%s\n", on ? "ON" : "OFF", on ? "LOW" : "HIGH");
}

void setText(const char* message) {
  strncpy(tftText, message, sizeof(tftText) - 1);
  tftText[sizeof(tftText) - 1] = '\0';
  renderTFT();
  publishState(TFT_STATE, tftText);
  Serial.printf("TFT text applied: %s\n", tftText);
}

void onMessage(char* topic, byte* payload, unsigned int len) {
  char msg[41];
  if (len == 0 || len >= sizeof(msg)) {
    Serial.println("Rejected empty or oversized MQTT payload");
    return;
  }
  memcpy(msg, payload, len);
  msg[len] = '\0';
  Serial.printf("MQTT RX [%s]: %s\n", topic, msg);
  if (!strcmp(topic, LED_SET)) {
    if (!strcmp(msg, "ON")) setLight(true);
    else if (!strcmp(msg, "OFF")) setLight(false);
  } else if (!strcmp(topic, FAN_SET)) {
    if (!strcmp(msg, "ON")) setFan(true);
    else if (!strcmp(msg, "OFF")) setFan(false);
  } else if (!strcmp(topic, TFT_SET)) {
    setText(msg);
  }
}

void publishDiscovery(const char* topic, const char* uid, const char* name,
                      const char* command, const char* state, bool isText) {
  char body[850];
  int n = snprintf(body, sizeof(body),
    "{\"name\":\"%s\",\"unique_id\":\"%s\","
    "\"command_topic\":\"%s\",\"state_topic\":\"%s\","
    "\"availability_topic\":\"%s\",\"payload_available\":\"online\","
    "\"payload_not_available\":\"offline\",%s"
    "\"device\":{\"identifiers\":[\"domivko_esp32_main\"],"
    "\"name\":\"Domivko ESP32\",\"manufacturer\":\"Domivko\","
    "\"model\":\"ESP32-WROOM-32\"}}",
    name, uid, command, state, AVAIL,
    isText ? "\"max\":40," : "\"payload_on\":\"ON\",\"payload_off\":\"OFF\"," );
  if (n <= 0 || n >= (int)sizeof(body)) {
    Serial.println("MQTT Discovery JSON too large");
    return;
  }
  Serial.printf("Discovery %s: %s\n", uid,
                mqtt.publish(topic, body, true) ? "OK" : "FAILED");
}

void connectMQTT() {
  if (WiFi.status() != WL_CONNECTED || mqtt.connected()) return;
  Serial.print("Connecting MQTT... ");
  if (!mqtt.connect(CLIENT_ID, MQTT_USER, MQTT_PASSWORD, AVAIL, 1, true, "offline")) {
    Serial.printf("failed state=%d\n", mqtt.state());
    return;
  }
  Serial.println("connected");
  mqtt.publish(LED_SET, "", true);
  mqtt.publish(FAN_SET, "", true);
  mqtt.publish(TFT_SET, "", true);
  mqtt.subscribe(LED_SET, 1);
  mqtt.subscribe(FAN_SET, 1);
  mqtt.subscribe(TFT_SET, 1);
  mqtt.publish(AVAIL, "online", true);
  publishDiscovery(DISC_LED, "domivko_esp32_led", "Світло", LED_SET, LED_STATE, false);
  publishDiscovery(DISC_FAN, "domivko_esp32_fan", "Вентилятор", FAN_SET, FAN_STATE, false);
  publishDiscovery(DISC_TFT, "domivko_esp32_tft", "Повідомлення TFT", TFT_SET, TFT_STATE, true);
  publishState(LED_STATE, ledOn ? "ON" : "OFF");
  publishState(FAN_STATE, fanOn ? "ON" : "OFF");
  publishState(TFT_STATE, tftText);
}

void setup() {
  digitalWrite(FAN_PIN, FAN_OFF_LEVEL);
  pinMode(FAN_PIN, OUTPUT);
  Serial.begin(115200);
  Serial.println("DOMIVKO combined firmware start");
  pixel.begin();
  pixel.clear();
  pixel.show();
  tft.init();
  tft.setRotation(3);  
  Serial.printf("TFT size: %d x %d\n", tft.width(), tft.height());
  renderTFT();
  digitalWrite(FAN_PIN, FAN_OFF_LEVEL);
  pixel.clear();
  pixel.show();
  Serial.printf("GPIO32 initial level: %d (expected 1 = OFF)\n", digitalRead(FAN_PIN));
  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMessage);
  mqtt.setBufferSize(2048);
  mqtt.setKeepAlive(30);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWifiAttempt = millis();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - lastWifiAttempt >= 10000) {
      lastWifiAttempt = millis();
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    delay(10);
    return;
  }
  if (!mqtt.connected()) {
    if (millis() - lastMQTTAttempt >= 5000) {
      lastMQTTAttempt = millis();
      connectMQTT();
    }
  } else {
    mqtt.loop();
  }
  delay(10);
}
