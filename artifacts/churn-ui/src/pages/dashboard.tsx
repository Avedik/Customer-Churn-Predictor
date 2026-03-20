import React, { useState } from "react";
import { useChurnHealth, useChurnPredict, type CustomerFeatures, type PredictionResult } from "@/hooks/use-churn";
import { Card, CardContent, CardHeader, CardTitle, Button, Input, Label, Select } from "@/components/ui";
import { Gauge } from "@/components/gauge";
import { ModelInfoPanel } from "@/components/model-info";
import { motion, AnimatePresence } from "framer-motion";
import { Activity, User, CreditCard, Play, Wand2, ShieldAlert, CheckCircle2, AlertTriangle, AlertOctagon } from "lucide-react";

// Initial empty state (or defaults)
const defaultFeatures: CustomerFeatures = {
  age: 35,
  gender: "female",
  region: "moscow",
  preferred_category: "clothing",
  device_type: "mobile",
  payment_method: "card",
  subscription_tier: "standard",
  days_since_registration: 365,
  total_orders: 12,
  total_spent: 45000,
  avg_order_value: 3750,
  last_order_days_ago: 90,
  num_categories_bought: 3,
  num_returns: 1,
  support_tickets: 2,
  discount_usage_rate: 0.3,
  session_count_30d: 8,
  page_views_30d: 45,
};

export default function Dashboard() {
  const { data: healthData, isLoading: healthLoading, isError: healthError } = useChurnHealth({
    query: {
      refetchInterval: (query) => {
        const loaded = query.state.data?.model_loaded;
        return loaded ? false : 8000;
      },
      retry: 20,
      retryDelay: 5000,
    },
  });
  const predictMutation = useChurnPredict();
  const [formData, setFormData] = useState<CustomerFeatures>(defaultFeatures);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value, type } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: type === "number" || type === "range" ? Number(value) : value,
    }));
  };

  const handlePredict = (e: React.FormEvent) => {
    e.preventDefault();
    predictMutation.mutate(
      { data: formData },
      {
        onSuccess: (res) => {
          setPrediction(res);
        },
      }
    );
  };

  const fillExample = (type: "high" | "low") => {
    if (type === "high") {
      setFormData({
        age: 24, gender: "male", region: "other", preferred_category: "electronics",
        device_type: "desktop", payment_method: "cash_on_delivery", subscription_tier: "free",
        days_since_registration: 60, total_orders: 1, total_spent: 1200, avg_order_value: 1200,
        last_order_days_ago: 55, num_categories_bought: 1, num_returns: 1, support_tickets: 4,
        discount_usage_rate: 0.0, session_count_30d: 0, page_views_30d: 5
      });
    } else {
      setFormData({
        age: 42, gender: "female", region: "moscow", preferred_category: "home",
        device_type: "mobile", payment_method: "card", subscription_tier: "premium",
        days_since_registration: 1200, total_orders: 145, total_spent: 320000, avg_order_value: 2200,
        last_order_days_ago: 5, num_categories_bought: 5, num_returns: 2, support_tickets: 0,
        discount_usage_rate: 0.8, session_count_30d: 25, page_views_30d: 340
      });
    }
  };

  const isModelReady = healthData?.model_loaded === true;
  const isWarmingUp = (healthLoading || healthError || !isModelReady) && !isModelReady;

  return (
    <div className="min-h-screen pb-20">
      {/* Header */}
      <header className="sticky top-0 z-50 bg-background/80 backdrop-blur-xl border-b border-white/5">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-20 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary to-accent flex items-center justify-center text-primary-foreground shadow-lg shadow-primary/20">
              <Activity className="w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-display font-bold text-foreground leading-tight">ChurnAI</h1>
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-widest">Прогноз оттока клиентов</p>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            <div className={`px-4 py-1.5 rounded-full text-sm font-medium border flex items-center gap-2 ${
              isModelReady
                ? 'bg-success/10 text-success border-success/20'
                : 'bg-warning/10 text-warning border-warning/20'
            }`}>
              <div className={`w-2 h-2 rounded-full animate-pulse ${isModelReady ? 'bg-success' : 'bg-warning'}`} />
              {isModelReady ? 'Модель активна' : 'Прогрев сервера...'}
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-8">
        {isWarmingUp && (
          <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="mb-8 p-4 rounded-xl bg-warning/10 border border-warning/20 flex items-start gap-3 text-warning">
            <div className="w-5 h-5 shrink-0 mt-0.5 rounded-full border-2 border-warning border-t-transparent animate-spin" />
            <div>
              <h3 className="font-semibold">Сервер запускается</h3>
              <p className="text-sm mt-1 opacity-90">Идёт загрузка модели CatBoost. Это занимает около 3–5 минут при первом запуске. Страница обновится автоматически.</p>
            </div>
          </motion.div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Left Column: Form */}
          <div className="lg:col-span-8 space-y-6">
            <form onSubmit={handlePredict}>
              <Card className="border-t-4 border-t-primary">
                <CardHeader className="flex flex-row items-center justify-between border-b border-white/5 pb-4">
                  <div className="flex items-center gap-3">
                    <div className="p-2 rounded-lg bg-white/5">
                      <User className="w-5 h-5 text-primary" />
                    </div>
                    <CardTitle>Профиль клиента</CardTitle>
                  </div>
                  <div className="flex gap-2">
                    <Button type="button" variant="outline" size="sm" onClick={() => fillExample("low")} className="text-xs hidden sm:flex">
                      <Wand2 className="w-3 h-3 mr-2" /> Лояльный клиент
                    </Button>
                    <Button type="button" variant="outline" size="sm" onClick={() => fillExample("high")} className="text-xs">
                      <Wand2 className="w-3 h-3 mr-2" /> Уходящий клиент
                    </Button>
                  </div>
                </CardHeader>
                
                <CardContent className="pt-6 space-y-8">
                  {/* Section 1: Demographics */}
                  <div>
                    <h3 className="text-sm font-semibold text-primary uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-primary/50"></span> Демография
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
                      <div className="space-y-2">
                        <Label>Возраст</Label>
                        <Input type="number" name="age" min={18} max={100} required value={formData.age} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Пол</Label>
                        <Select name="gender" value={formData.gender} onChange={handleInputChange}>
                          <option value="female">Женский</option>
                          <option value="male">Мужской</option>
                          <option value="other">Другой</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Регион</Label>
                        <Select name="region" value={formData.region} onChange={handleInputChange}>
                          <option value="moscow">Москва</option>
                          <option value="spb">Санкт-Петербург</option>
                          <option value="novosibirsk">Новосибирск</option>
                          <option value="ekaterinburg">Екатеринбург</option>
                          <option value="other">Другой</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Подписка</Label>
                        <Select name="subscription_tier" value={formData.subscription_tier} onChange={handleInputChange}>
                          <option value="free">Бесплатная</option>
                          <option value="standard">Стандартная</option>
                          <option value="premium">Премиум</option>
                        </Select>
                      </div>
                    </div>
                  </div>

                  {/* Section 2: Behavior */}
                  <div>
                    <h3 className="text-sm font-semibold text-accent uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-accent/50"></span> Поведение и предпочтения
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="space-y-2">
                        <Label>Любимая категория</Label>
                        <Select name="preferred_category" value={formData.preferred_category} onChange={handleInputChange}>
                          <option value="electronics">Электроника</option>
                          <option value="clothing">Одежда</option>
                          <option value="food">Продукты</option>
                          <option value="home">Дом</option>
                          <option value="sports">Спорт</option>
                          <option value="beauty">Красота</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Тип устройства</Label>
                        <Select name="device_type" value={formData.device_type} onChange={handleInputChange}>
                          <option value="mobile">Мобильный</option>
                          <option value="desktop">Компьютер</option>
                          <option value="tablet">Планшет</option>
                        </Select>
                      </div>
                      <div className="space-y-2">
                        <Label>Способ оплаты</Label>
                        <Select name="payment_method" value={formData.payment_method} onChange={handleInputChange}>
                          <option value="card">Банковская карта</option>
                          <option value="sbp">СБП</option>
                          <option value="wallet">Электронный кошелёк</option>
                          <option value="cash_on_delivery">Наличные при доставке</option>
                        </Select>
                      </div>
                    </div>
                  </div>

                  {/* Section 3: Engagement Metrics */}
                  <div>
                    <h3 className="text-sm font-semibold text-emerald-400 uppercase tracking-widest mb-4 flex items-center gap-2">
                      <span className="w-6 h-[1px] bg-emerald-400/50"></span> Активность и история
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                      <div className="space-y-2">
                        <Label>Дней с регистрации</Label>
                        <Input type="number" name="days_since_registration" min={1} required value={formData.days_since_registration} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Всего заказов</Label>
                        <Input type="number" name="total_orders" min={0} required value={formData.total_orders} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Потрачено (руб)</Label>
                        <Input type="number" name="total_spent" min={0} required value={formData.total_spent} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Средний чек</Label>
                        <Input type="number" name="avg_order_value" min={0} required value={formData.avg_order_value} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Дней с последнего заказа</Label>
                        <Input type="number" name="last_order_days_ago" min={1} required value={formData.last_order_days_ago} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Категорий куплено</Label>
                        <Input type="number" name="num_categories_bought" min={1} max={6} required value={formData.num_categories_bought} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Возвраты</Label>
                        <Input type="number" name="num_returns" min={0} required value={formData.num_returns} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Обращения в поддержку</Label>
                        <Input type="number" name="support_tickets" min={0} required value={formData.support_tickets} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Использование скидок (0–1)</Label>
                        <Input type="number" name="discount_usage_rate" min={0} max={1} step={0.01} required value={formData.discount_usage_rate} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Сессий за 30 дней</Label>
                        <Input type="number" name="session_count_30d" min={0} required value={formData.session_count_30d} onChange={handleInputChange} />
                      </div>
                      <div className="space-y-2">
                        <Label>Просмотров за 30 дней</Label>
                        <Input type="number" name="page_views_30d" min={0} required value={formData.page_views_30d} onChange={handleInputChange} />
                      </div>
                    </div>
                  </div>

                </CardContent>
              </Card>

              <div className="mt-6 flex justify-end">
                <Button type="submit" size="lg" className="w-full sm:w-auto" isLoading={predictMutation.isPending} disabled={!isModelReady}>
                  <Play className="w-5 h-5 mr-2 fill-current" />
                  Запустить прогноз
                </Button>
              </div>
            </form>
          </div>

          {/* Right Column: Results */}
          <div className="lg:col-span-4">
            <div className="sticky top-28 space-y-6">
              <AnimatePresence mode="wait">
                {prediction ? (
                  <motion.div
                    key="result"
                    initial={{ opacity: 0, scale: 0.95, y: 20 }}
                    animate={{ opacity: 1, scale: 1, y: 0 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ type: "spring", bounce: 0.4 }}
                  >
                    <Card className="overflow-hidden border-t-4" style={{ 
                      borderTopColor: prediction.risk_level === 'high' ? 'var(--color-destructive)' : 
                                      prediction.risk_level === 'medium' ? 'var(--color-warning)' : 
                                      'var(--color-success)' 
                    }}>
                      <CardContent className="p-8 flex flex-col items-center text-center relative">
                        {/* Background glow based on risk */}
                        <div className="absolute inset-0 opacity-10 pointer-events-none" style={{
                          background: `radial-gradient(circle at 50% 30%, ${
                            prediction.risk_level === 'high' ? 'var(--color-destructive)' : 
                            prediction.risk_level === 'medium' ? 'var(--color-warning)' : 
                            'var(--color-success)'
                          }, transparent 70%)`
                        }} />

                        <h3 className="text-xl font-display font-bold text-foreground mb-8">Анализ оттока</h3>
                        
                        <Gauge 
                          value={prediction.churn_probability * 100} 
                          color={
                            prediction.risk_level === 'high' ? 'hsl(var(--destructive))' : 
                            prediction.risk_level === 'medium' ? 'hsl(var(--warning))' : 
                            'hsl(var(--success))'
                          } 
                        />

                        <div className="mt-8 space-y-4 w-full">
                          <div className={`py-3 px-4 rounded-xl flex items-center justify-center gap-2 border font-bold tracking-wide uppercase text-sm ${
                            prediction.risk_level === 'high' ? 'bg-destructive/10 text-destructive border-destructive/20' : 
                            prediction.risk_level === 'medium' ? 'bg-warning/10 text-warning border-warning/20' : 
                            'bg-success/10 text-success border-success/20'
                          }`}>
                            {prediction.risk_level === 'high' && <AlertOctagon className="w-5 h-5" />}
                            {prediction.risk_level === 'medium' && <AlertTriangle className="w-5 h-5" />}
                            {prediction.risk_level === 'low' && <CheckCircle2 className="w-5 h-5" />}
                            {{high: 'Высокий риск', medium: 'Средний риск', low: 'Низкий риск'}[prediction.risk_level] ?? prediction.risk_level}
                          </div>

                          <div className="bg-secondary/50 rounded-xl p-4 text-sm text-left text-muted-foreground border border-white/5">
                            <p className="mb-2"><strong>Рекомендация:</strong></p>
                            {prediction.risk_level === 'high' && (
                              <p className="text-destructive/90">Требуется немедленное вмешательство. Предложите персональную скидку и свяжитесь с клиентом через поддержку.</p>
                            )}
                            {prediction.risk_level === 'medium' && (
                              <p className="text-warning/90">Наблюдайте за клиентом. Подключите к стандартным retention-кампаниям и напомните о преимуществах подписки.</p>
                            )}
                            {prediction.risk_level === 'low' && (
                              <p className="text-success/90">Клиент лоялен. Сосредоточьтесь на допродажах и расширении корзины вместо удержания.</p>
                            )}
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  </motion.div>
                ) : (
                  <motion.div
                    key="empty"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                  >
                    <Card className="border-dashed border-2 border-border/50 bg-transparent shadow-none">
                      <CardContent className="flex flex-col items-center justify-center text-center p-12 h-[480px]">
                        <div className="w-20 h-20 rounded-full bg-secondary flex items-center justify-center mb-6">
                          <CreditCard className="w-8 h-8 text-muted-foreground opacity-50" />
                        </div>
                        <h3 className="text-xl font-display font-semibold text-foreground mb-2">Ожидание данных</h3>
                        <p className="text-sm text-muted-foreground max-w-[250px]">
                          Заполните профиль клиента и запустите модель, чтобы получить прогноз оттока.
                        </p>
                      </CardContent>
                    </Card>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </div>

        {/* Bottom Section: Model Info */}
        <div className="mt-8">
          <ModelInfoPanel />
        </div>
      </main>
    </div>
  );
}
